import base64
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from abc import abstractmethod
from pathlib import Path

from .claude_code_cli import claude_code_tool_args
from .filestore import Files, FileStore

logger = logging.getLogger(__name__)

# Seconds a command may run before it is killed.
_COMMAND_TIMEOUT = 30

# Seconds to wait for output pipes to close after killing a timed-out check.
_DRAIN_TIMEOUT = 5


def _decode(data: str | bytes | None) -> str:
    """Normalise subprocess output (str | bytes | None) to text."""
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode(errors="replace")
    return data


class ExecutionEnv:
    @abstractmethod
    def run(self, command: str):
        """
        Runs a command in the execution environment.
        """
        raise NotImplementedError

    @abstractmethod
    def upload(self, files: Files):
        """
        Uploads files to the execution environment.
        """
        raise NotImplementedError

    @abstractmethod
    def download(self) -> Files:
        """
        Downloads files from the execution environment.
        """
        raise NotImplementedError

    def cleanup(self) -> None:
        """
        Cleans up any resources used by the execution environment.
        Default implementation does nothing; subclasses can override.
        """


class SimpleExecutionEnv(FileStore, ExecutionEnv):
    """
    A simple execution environment that runs the code in the files.

    upload() and download() are inherited from FileStore.
    """

    def __init__(self, working_dir: Path | None = None):
        super().__init__(working_dir=working_dir)
        self._bin_dir: Path | None = None
        # Ensure 'python' command is available (macOS only has 'python3')
        if not shutil.which("python"):
            python3 = shutil.which("python3") or sys.executable
            if python3:
                self._bin_dir = Path(tempfile.mkdtemp(prefix="gptme-eval-bin-"))
                (self._bin_dir / "python").symlink_to(python3)

    def cleanup(self) -> None:
        """Clean up working directory and helper bin directory."""
        super().cleanup()
        if self._bin_dir and self._bin_dir.exists():
            shutil.rmtree(self._bin_dir, ignore_errors=True)

    @staticmethod
    def _kill_process_group(p: "subprocess.Popen") -> None:
        """SIGKILL the check's process group (or just the shell off POSIX)."""
        if os.name == "posix":
            try:
                # start_new_session makes the shell the group leader, so
                # its pid is also the process-group id. Killing the group
                # reaches children even if the shell itself already exited.
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                p.kill()
        else:
            p.kill()

    @staticmethod
    def _drain_after_kill(p: "subprocess.Popen") -> tuple[str, str]:
        """Collect output after a kill without blocking on leaked pipes.

        A descendant that called setsid() escapes the process-group kill and
        may keep stdout/stderr open indefinitely, so an unbounded
        communicate() would hang. Give up after a short grace period and
        return whatever was read.
        """
        try:
            stdout, stderr = p.communicate(timeout=_DRAIN_TIMEOUT)
        except subprocess.TimeoutExpired as e:
            logger.warning(
                "Check output pipes still open %ss after kill; "
                "returning partial output",
                _DRAIN_TIMEOUT,
            )
            stdout, stderr = _decode(e.output), _decode(e.stderr)
            # communicate() on Windows reads pipes on background threads.
            # After TimeoutExpired those threads still hold the stream lock,
            # so close() waits for them — and they wait for the descendant
            # to drop the pipe. That hang is the bug this drain exists to
            # prevent. POSIX close() does not take that lock; it is what
            # releases the parent from a leaked fd.
            if os.name == "posix":
                for pipe in (p.stdout, p.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
            try:
                p.wait(timeout=_DRAIN_TIMEOUT)
            except subprocess.TimeoutExpired:
                pass
        return stdout, stderr

    def run(self, command, silent=True) -> tuple[str, str, int]:
        if not silent:
            print("\n--- Start of run ---")
        # Use explicit shell invocation with list-based arguments for security.
        # This avoids shell=True which can be vulnerable to shell injection.
        # The command is passed to bash -c, similar to DockerExecutionEnv.
        env = None
        if self._bin_dir:
            env = os.environ.copy()
            env["PATH"] = str(self._bin_dir) + os.pathsep + env.get("PATH", "")
        p = subprocess.Popen(
            ["/bin/bash", "-c", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.working_dir,
            env=env,
            text=True,
            start_new_session=os.name == "posix",
        )
        if not silent:
            print("$", command)
        # Use communicate() to read both pipes concurrently, avoiding the
        # deadlock that sequential readline() causes when one pipe's buffer
        # fills while the other is blocked waiting for data.
        try:
            stdout_full, stderr_full = p.communicate(timeout=_COMMAND_TIMEOUT)
        except subprocess.TimeoutExpired:
            if not silent:
                print("Timeout!")
            # The shell's child processes inherit the stdout/stderr pipes, so
            # killing only the shell leaves communicate() blocked until they
            # exit. Kill the whole process group instead.
            self._kill_process_group(p)
            stdout_full, stderr_full = self._drain_after_kill(p)
        except KeyboardInterrupt:
            # start_new_session puts the check outside the terminal's
            # foreground process group, so Ctrl-C no longer reaches it.
            self._kill_process_group(p)
            self._drain_after_kill(p)
            raise

        if not silent:
            if stdout_full:
                print(stdout_full, end="")
            if stderr_full:
                print(stderr_full, end="")
            print("--- Finished run ---\n")
        if p.returncode is None:
            # Drain gave up while the shell was still unreaped (stuck in
            # uninterruptible I/O, or the non-POSIX kill only targeting the
            # shell). A defined failure status beats AssertionError, and
            # under python -O the old assert would have returned None.
            returncode = -signal.SIGKILL if os.name == "posix" else 1
        else:
            returncode = p.returncode
        return stdout_full, stderr_full, returncode


class DockerExecutionEnv(ExecutionEnv):
    """
    Docker-based execution environment for isolated command execution.

    Prevents host environment pollution (e.g., git config) by running all
    commands inside a Docker container. Uses volume mounts for file transfer.

    Args:
        image: Docker image to use (default: gptme-eval:latest)
        working_dir: Working directory inside container (default: /workspace)
        host_dir: Host directory to mount (default: temp directory)
    """

    def __init__(
        self,
        image: str = "gptme-eval:latest",
        working_dir: str = "/workspace",
        host_dir: Path | None = None,
    ):
        self.image = image
        self.working_dir = working_dir
        self._owns_host_dir = host_dir is None
        self.host_dir = host_dir or Path(tempfile.mkdtemp(prefix="gptme-docker-"))
        self.host_dir.mkdir(parents=True, exist_ok=True)
        self.container_id: str | None = None

    def start_container(self) -> None:
        """Start Docker container with volume mount."""
        try:
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "-v",
                    f"{self.host_dir}:{self.working_dir}",
                    self.image,
                    "tail",
                    "-f",
                    "/dev/null",  # Keep container alive
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            self.container_id = result.stdout.strip()
        except subprocess.CalledProcessError as e:
            error_msg = f"Failed to start Docker container with image '{self.image}'.\n"
            if "Unable to find image" in e.stderr or "No such image" in e.stderr:
                error_msg += "Docker image not found. Build it with: make build-docker"
            else:
                error_msg += f"Error: {e.stderr}"
            raise RuntimeError(error_msg) from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"Timed out starting Docker container with image '{self.image}' after {e.timeout}s."
            ) from e

    def run(self, command: str, silent: bool = True) -> tuple[str, str, int]:
        """Execute command inside Docker container."""
        if not self.container_id:
            self.start_container()

        # Ensure container_id is not None (mypy type narrowing)
        assert self.container_id is not None

        if not silent:
            print("\n--- Start of run (Docker) ---")
            print("$", command)

        # Execute command in Docker container
        p = subprocess.Popen(
            [
                "docker",
                "exec",
                "-i",
                "-w",
                self.working_dir,
                self.container_id,
                "/bin/bash",
                "-c",
                command,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # Use communicate() to read both pipes concurrently, avoiding the
        # deadlock that sequential readline() causes when one pipe's buffer
        # fills while the other is blocked waiting for data.
        try:
            stdout_full, stderr_full = p.communicate(timeout=_COMMAND_TIMEOUT)
        except subprocess.TimeoutExpired:
            if not silent:
                print("Timeout!")
            p.kill()
            # Stop container to terminate the running command
            if self.container_id:
                try:
                    subprocess.run(
                        ["docker", "stop", self.container_id],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                except subprocess.TimeoutExpired:
                    pass  # best-effort; cleanup() will handle removal
            stdout_full, stderr_full = p.communicate()

        if not silent:
            if stdout_full:
                print(stdout_full, end="")
            if stderr_full:
                print(stderr_full, end="")
            print("--- Finished run (Docker) ---\n")

        assert p.returncode is not None
        return stdout_full, stderr_full, p.returncode

    def upload(self, files: Files) -> None:
        """Upload files to container via mounted host directory."""
        for name, content in files.items():
            path = self.host_dir / name
            # Validate path stays within host_dir to prevent path traversal
            # (matches FileStore.upload check)
            try:
                path.resolve().relative_to(self.host_dir.resolve())
            except ValueError as err:
                raise ValueError(f"Path traversal detected: {name}") from err
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, str):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
            elif isinstance(content, bytes):
                with open(path, "wb") as f:
                    f.write(base64.b64decode(content))

    def download(self) -> Files:
        """Download files from container via mounted host directory."""
        files: Files = {}
        for path in self.host_dir.glob("**/*"):
            if path.is_file():
                rel_path = path.relative_to(self.host_dir)
                try:
                    with open(path, encoding="utf-8") as f:
                        files[str(rel_path)] = f.read()
                except UnicodeDecodeError:
                    with open(path, "rb") as f:
                        files[str(rel_path)] = base64.b64encode(f.read())
        return files

    def cleanup(self) -> None:
        """Stop and remove Docker container, then clean up auto-created host_dir."""
        if self.container_id:
            try:
                subprocess.run(
                    ["docker", "stop", self.container_id],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
            except subprocess.TimeoutExpired:
                pass  # best-effort; proceed to docker rm
            try:
                subprocess.run(
                    ["docker", "rm", "-f", self.container_id],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                )
            except subprocess.TimeoutExpired:
                pass  # best-effort cleanup
            self.container_id = None
        if self._owns_host_dir and self.host_dir.exists():
            shutil.rmtree(self.host_dir, ignore_errors=True)

    def __del__(self) -> None:
        """Cleanup container on object destruction."""
        self.cleanup()


class OpenShellExecutionEnv(FileStore, ExecutionEnv):
    """
    OpenShell-based execution environment with kernel-enforced policy.

    Provides Landlock (filesystem) + seccomp (network) isolation for the
    *check* command, with credential injection via providers rather than raw
    env-var passthrough.

    Scope note: this only changes where the eval *check* runs. When the agent
    runs locally (``use_docker=False``), it still executes on the host with the
    host environment; when ``--use-docker`` is set, the agent's own container is
    unchanged and still receives the configured provider keys. Hardening agent
    execution is a separate change (see ErikBjare/bob#1316).

    Requires:
    - OpenShell installed from its release package
    - A registered OpenShell gateway (the package installs a user service)
    - Docker 28.0+ / Podman 5.x / K8s as the container runtime

    Enable with ``GPTME_EVAL_ENV=openshell``; Docker remains the default.

    Provider keys (OPENAI_API_KEY etc.) should be declared in a providers yaml
    and injected by the supervisor, rather than passed via ``DOCKER_ENV_PASSTHROUGH``.
    """

    def __init__(
        self,
        image: str = "gptme-eval:latest",
        working_dir: str = "/workspace",
        host_dir: Path | None = None,
        gateway_url: str | None = None,
    ):
        super().__init__(working_dir=host_dir)
        self.image = image
        self.container_working_dir = working_dir
        self.gateway_url = gateway_url or os.environ.get("OPENSHELL_GATEWAY_ENDPOINT")
        self.sandbox_id: str | None = None
        #: Set by ``download()`` when artifacts could not be fully copied back
        #: (gateway failure or timeout). The runner surfaces this in the check's
        #: stderr so a partial file set is never scored silently.
        self.download_failed: bool = False

    def _ensure_openshell(self) -> None:
        """Check that the openshell CLI is available."""
        if not shutil.which("openshell"):
            raise RuntimeError(
                "openshell CLI not found. Follow the OpenShell installation guide; "
                "the release package installs both the CLI and gateway"
            )

    def _gateway_args(self) -> list[str]:
        """Return an explicit gateway override when one was configured."""
        return ["--gateway-endpoint", self.gateway_url] if self.gateway_url else []

    def _create_sandbox(self) -> None:
        """Create an OpenShell sandbox and store its name."""
        self._ensure_openshell()
        result = subprocess.run(
            [
                "openshell",
                *self._gateway_args(),
                "sandbox",
                "create",
                "--from",
                self.image,
                "--output",
                "json",
                "--detach",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to create OpenShell sandbox from image '{self.image}'.\n"
                f"Error: {result.stderr.strip()}"
            )
        try:
            sandbox = json.loads(result.stdout)
            self.sandbox_id = sandbox["name"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "OpenShell returned invalid sandbox metadata: "
                f"{result.stdout.strip() or '<empty>'}"
            ) from exc

    def run(self, command: str, silent: bool = True) -> tuple[str, str, int]:
        """Execute command inside the OpenShell sandbox."""
        if not self.sandbox_id:
            self._create_sandbox()
        assert self.sandbox_id is not None

        if not silent:
            print("\n--- Start of run (OpenShell) ---")
            print("$", command)

        try:
            result = subprocess.run(
                [
                    "openshell",
                    *self._gateway_args(),
                    "sandbox",
                    "exec",
                    "--name",
                    self.sandbox_id,
                    "--workdir",
                    self.container_working_dir,
                    "--",
                    # Enforce the timeout *inside* the sandbox so the command's
                    # process tree is killed there (coreutils `timeout` exits 124).
                    # 30s matches the local/Docker check deadline; the outer
                    # subprocess timeout is only a backstop for a hung gateway
                    # client, not the primary deadline.
                    "timeout",
                    "30",
                    "/bin/bash",
                    "-c",
                    command,
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=45,
            )
            stdout_run, stderr_run, returncode = (
                result.stdout,
                result.stderr,
                result.returncode,
            )
        except subprocess.TimeoutExpired as exc:
            # Match DockerExecutionEnv: return the partial output and a
            # non-zero status instead of raising, so check evaluation still
            # runs and records a real failure rather than a generic error.
            # The sandbox-side `timeout 30` normally enforces the check
            # deadline; reaching here means the gateway client itself is hung.
            # Keep the sandbox ID so `download()` can still retrieve whatever
            # the check produced before the backstop fired (the runner calls
            # `cleanup()`, which deletes the sandbox, in its `finally`).
            if not silent:
                print("Timeout!")
            stdout_run = _decode(exc.stdout)
            stderr_run = _decode(exc.stderr)
            if stderr_run and not stderr_run.endswith("\n"):
                stderr_run += "\n"
            stderr_run += "Command timed out (gateway backstop, 45s)."
            returncode = 124

        if not silent:
            if stdout_run:
                print(stdout_run, end="")
            if stderr_run:
                print(stderr_run, end="")
            print("--- Finished run (OpenShell) ---\n")

        return stdout_run, stderr_run, returncode

    def upload(self, files: Files) -> None:
        """Stage files locally, then sync the whole staging tree to the sandbox.

        Syncing the directory (rather than mapping individual files) preserves
        non-listed workspace state such as ``.git`` history, matching the local
        ``SimpleExecutionEnv`` semantics used by non-Docker runs.
        """
        # Write to the local staging dir first (FileStore handles this)
        super().upload(files)
        if not self.sandbox_id:
            self._create_sandbox()
        assert self.sandbox_id is not None
        result = subprocess.run(
            [
                "openshell",
                *self._gateway_args(),
                "sandbox",
                "upload",
                self.sandbox_id,
                str(self.working_dir),
                self.container_working_dir,
                "--no-git-ignore",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to upload to sandbox: {result.stderr.strip()}")

    def download(self) -> Files:
        """Download the sandbox working directory into a fresh staging dir.

        Downloading into a fresh directory (rather than the upload staging dir)
        avoids returning stale local copies of files the sandbox deleted.

        This never raises. If the gateway is unresponsive — e.g. after the
        ``run()`` backstop fired and retained the sandbox name — a failed or
        timed-out download would otherwise escape before check evaluation and
        replace the check's partial output and exit code with a generic error
        and zero case results. Instead we log and return whatever was copied,
        so checks still run against the artifacts that did make it across.
        """
        self.download_failed = False
        if not self.sandbox_id:
            return {}
        files: Files = {}
        with tempfile.TemporaryDirectory(prefix="gptme-openshell-dl-") as tmp:
            dest = Path(tmp)
            try:
                result = subprocess.run(
                    [
                        "openshell",
                        *self._gateway_args(),
                        "sandbox",
                        "download",
                        self.sandbox_id,
                        self.container_working_dir,
                        str(dest),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if result.returncode != 0:
                    self.download_failed = True
                    logger.warning(
                        "Failed to download from OpenShell sandbox %s (exit %d): %s. "
                        "Returning partial artifacts.",
                        self.sandbox_id,
                        result.returncode,
                        result.stderr.strip(),
                    )
            except subprocess.TimeoutExpired:
                self.download_failed = True
                logger.warning(
                    "Timed out downloading from OpenShell sandbox %s (60s). "
                    "Returning partial artifacts.",
                    self.sandbox_id,
                )
            for path in dest.glob("**/*"):
                if not path.is_file():
                    continue
                key = str(path.relative_to(dest))
                try:
                    files[key] = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    files[key] = base64.b64encode(path.read_bytes())
        return files

    def cleanup(self) -> None:
        """Delete the sandbox and remove local staging dir.

        On a failed delete the sandbox ID is retained (instead of cleared) so
        the caller can retry or report it, rather than leaking an allocated
        sandbox with no handle.

        ``super().cleanup()`` (``FileStore``) only removes the working dir when
        it was auto-created (``_is_temp``). When ``host_dir`` points at the
        agent workspace (as ``run.py`` does), it is *not* removed.

        This never raises: ``cleanup()`` runs in the runner's ``finally``, so
        an exception here would mask the run result (a successful check
        reported as a generic eval error) and skip the local staging-dir
        removal. A slow/wedged gateway is logged and the sandbox ID retained.
        """
        if self.sandbox_id:
            try:
                result = subprocess.run(
                    [
                        "openshell",
                        *self._gateway_args(),
                        "sandbox",
                        "delete",
                        self.sandbox_id,
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0:
                    self.sandbox_id = None
                else:
                    logger.warning(
                        "Failed to delete OpenShell sandbox %s (exit %d): %s. "
                        "Sandbox left allocated; delete it manually.",
                        self.sandbox_id,
                        result.returncode,
                        result.stderr.strip(),
                    )
            except subprocess.TimeoutExpired:
                logger.warning(
                    "Timed out deleting OpenShell sandbox %s (10s). "
                    "Sandbox left allocated; delete it manually.",
                    self.sandbox_id,
                )
        super().cleanup()

    def __del__(self) -> None:
        """Cleanup sandbox on object destruction."""
        self.cleanup()


# Environment variable passthrough configuration
# These are the API keys and config vars that should be passed to Docker containers
DOCKER_ENV_PASSTHROUGH = [
    # OpenAI
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    # Anthropic
    "ANTHROPIC_API_KEY",
    # Google
    "GOOGLE_API_KEY",
    # Groq
    "GROQ_API_KEY",
    # OpenRouter
    "OPENROUTER_API_KEY",
    # Azure OpenAI
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    # Deepseek
    "DEEPSEEK_API_KEY",
    # xAI
    "XAI_API_KEY",
    # Local/Custom
    "OLLAMA_BASE_URL",
    # gptme specific
    "GPTME_MODEL",
    "GPTME_TOOL_FORMAT",
]


class DockerGPTMeEnv(DockerExecutionEnv):
    """
    Docker-based execution environment that runs gptme itself inside Docker.

    This provides full isolation for evals by running the entire gptme CLI
    inside a Docker container, not just the verification commands.

    Benefits:
    - Full isolation: gptme and all tool execution contained
    - No host pollution: git config, file modifications stay in container
    - Security: Untrusted code execution sandboxed
    - Reproducibility: Consistent environment across runs

    Args:
        image: Docker image with gptme installed (default: gptme-eval:latest)
        working_dir: Working directory inside container (default: /workspace)
        host_dir: Host directory to mount (default: temp directory)
        log_dir: Directory to store gptme logs (default: host_dir/logs)
        timeout: Timeout for gptme execution in seconds (default: 300)
        env_passthrough: List of env vars to pass to container
    """

    def __init__(
        self,
        image: str = "gptme-eval:latest",
        working_dir: str = "/workspace",
        host_dir: Path | None = None,
        log_dir: Path | None = None,
        timeout: int = 300,
        env_passthrough: list[str] | None = None,
    ):
        super().__init__(image=image, working_dir=working_dir, host_dir=host_dir)
        self.log_dir = log_dir or (self.host_dir / "logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.env_passthrough = env_passthrough or DOCKER_ENV_PASSTHROUGH

    def _get_env_args(self) -> list[str]:
        """Get Docker -e arguments for environment variable passthrough.

        Uses ``-e VAR`` (without ``=value``) so Docker reads the value from the
        host environment at runtime.  This keeps secrets out of the process
        argument list visible via ``ps aux`` or ``/proc/<pid>/cmdline``.
        """
        env_args: list[str] = []
        for var in self.env_passthrough:
            if os.environ.get(var):
                env_args.extend(["-e", var])
        return env_args

    def start_container(self) -> None:
        """Start Docker container with volume mount and env passthrough."""
        try:
            cmd = [
                "docker",
                "run",
                "-d",
                "-e",
                "GPTME_LOGS_HOME=/app/logs",  # Tell gptme to use mounted logs dir
                "-e",
                "GPTME_RUN_KIND=eval",
                "-v",
                f"{self.host_dir}:{self.working_dir}",
                "-v",
                f"{self.log_dir}:/app/logs",  # Mount logs directory
            ]
            # Add environment variable passthrough
            cmd.extend(self._get_env_args())
            cmd.extend(
                [
                    self.image,
                    "tail",
                    "-f",
                    "/dev/null",  # Keep container alive
                ]
            )

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=120,  # 2 min cap for docker startup / image pull
            )
            self.container_id = result.stdout.strip()
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"Docker container startup timed out after 120s for image '{self.image}'. "
                "The image may need to be pre-pulled: docker pull gptme-eval:latest"
            ) from e
        except subprocess.CalledProcessError as e:
            error_msg = f"Failed to start Docker container with image '{self.image}'.\n"
            if "Unable to find image" in e.stderr or "No such image" in e.stderr:
                error_msg += "Docker image not found. Build it with: make build-docker"
            else:
                error_msg += f"Error: {e.stderr}"
            raise RuntimeError(error_msg) from e

    def run_gptme(
        self,
        prompt: str,
        model: str,
        tool_format: str = "markdown",
        tools: list[str] | None = None,
        system_prompt: str | None = None,
    ) -> tuple[str, str, int]:
        """
        Run gptme CLI inside the Docker container.

        Args:
            prompt: The user prompt to process
            model: Model identifier (e.g., "openai/gpt-4o")
            tool_format: Tool format to use (default: "markdown")
            tools: List of tools to enable (default: all)
            system_prompt: Custom system prompt (default: None)

        Returns:
            Tuple of (stdout, stderr, exit_code)
        """
        if not self.container_id:
            self.start_container()

        assert self.container_id is not None

        # Build gptme CLI command
        # Use -n for non-interactive mode
        # All parameters are shell-escaped for safety
        cmd_parts = [
            "python",
            "-m",
            "gptme",
            "-n",  # Non-interactive
            "--model",
            shlex.quote(model),
            "--tool-format",
            shlex.quote(tool_format),
        ]

        # Add tools if specified (each tool name escaped)
        if tools:
            for tool in tools:
                cmd_parts.extend(["--tool", shlex.quote(tool)])

        # Add system prompt if specified (escaped)
        if system_prompt:
            cmd_parts.extend(["--system", shlex.quote(system_prompt)])

        # Add the user prompt (properly escaped using shlex)
        cmd_parts.append(shlex.quote(prompt))

        command = " ".join(cmd_parts)

        start = time.time()
        print("\n--- Start of gptme execution (Docker) ---")
        print(f"Model: {model}")
        print(f"Tool format: {tool_format}")
        print(
            f"Prompt: {prompt[:100]}..." if len(prompt) > 100 else f"Prompt: {prompt}"
        )

        # Execute gptme in Docker container
        p = subprocess.Popen(
            [
                "docker",
                "exec",
                "-i",
                "-w",
                self.working_dir,
                self.container_id,
                "/bin/bash",
                "-c",
                command,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # Use communicate() to read both pipes concurrently, avoiding the
        # deadlock that sequential readline() causes when one pipe's buffer
        # fills while the other is blocked waiting for data.
        try:
            stdout_full, stderr_full = p.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            print(f"Timeout after {self.timeout}s!")
            p.kill()
            # Stop container to terminate gptme
            if self.container_id:
                try:
                    subprocess.run(
                        ["docker", "stop", self.container_id],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                except subprocess.TimeoutExpired:
                    pass  # best-effort; cleanup() will handle removal
            stdout_full, stderr_full = p.communicate()

        if stdout_full:
            print(stdout_full, end="")
        if stderr_full:
            print(stderr_full, end="")

        duration = time.time() - start
        print(f"--- Finished gptme execution (Docker) in {duration:.1f}s ---\n")

        assert p.returncode is not None
        return stdout_full, stderr_full, p.returncode

    def get_logs(self) -> dict[str, str]:
        """
        Retrieve gptme logs from the container.

        Returns:
            Dictionary mapping log file names to their contents
        """
        logs: dict[str, str] = {}
        for path in self.log_dir.glob("**/*.jsonl"):
            try:
                with open(path, encoding="utf-8") as f:
                    logs[str(path.relative_to(self.log_dir))] = f.read()
            except (OSError, UnicodeDecodeError):
                pass
        return logs


# Claude Code only needs the Anthropic API key for Docker passthrough
CLAUDE_CODE_ENV_PASSTHROUGH = [
    "ANTHROPIC_API_KEY",
]


class DockerClaudeCodeEnv(DockerExecutionEnv):
    """
    Docker-based execution environment for running Claude Code CLI inside Docker.

    Mirrors :class:`DockerGPTMeEnv` but runs ``claude -p`` instead of
    ``python -m gptme``, providing full isolation for Claude Code eval runs.

    The Docker image must have the Claude Code CLI installed
    (``npm install -g @anthropic-ai/claude-code``).

    Args:
        image: Docker image with Claude Code installed (default: gptme-eval:latest)
        working_dir: Working directory inside container (default: /workspace)
        host_dir: Host directory to mount (default: temp directory)
        timeout: Timeout for Claude Code execution in seconds (default: 600)
        env_passthrough: List of env vars to pass to container
    """

    def __init__(
        self,
        image: str = "gptme-eval:latest",
        working_dir: str = "/workspace",
        host_dir: Path | None = None,
        timeout: int = 600,
        env_passthrough: list[str] | None = None,
    ):
        super().__init__(image=image, working_dir=working_dir, host_dir=host_dir)
        self.timeout = timeout
        self.env_passthrough = env_passthrough or CLAUDE_CODE_ENV_PASSTHROUGH

    def _get_env_args(self) -> list[str]:
        """Get Docker -e arguments for environment variable passthrough.

        Uses ``-e VAR`` (without ``=value``) so Docker reads the value from the
        host environment at runtime.  This keeps secrets out of the process
        argument list visible via ``ps aux`` or ``/proc/<pid>/cmdline``.
        """
        env_args: list[str] = []
        for var in self.env_passthrough:
            if os.environ.get(var):
                env_args.extend(["-e", var])
        return env_args

    def start_container(self) -> None:
        """Start Docker container with volume mount and env passthrough."""
        try:
            cmd = [
                "docker",
                "run",
                "-d",
                "-v",
                f"{self.host_dir}:{self.working_dir}",
            ]
            cmd.extend(self._get_env_args())
            cmd.extend(
                [
                    self.image,
                    "tail",
                    "-f",
                    "/dev/null",
                ]
            )

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=120,  # 2 min cap for docker startup / image pull
            )
            self.container_id = result.stdout.strip()
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"Docker container startup timed out after 120s for image '{self.image}'. "
                "The image may need to be pre-pulled: docker pull gptme-eval:latest"
            ) from e
        except subprocess.CalledProcessError as e:
            error_msg = f"Failed to start Docker container with image '{self.image}'.\n"
            if "Unable to find image" in e.stderr or "No such image" in e.stderr:
                error_msg += (
                    "Docker image not found. Build it with: make build-docker\n"
                    "Ensure the image includes Claude Code CLI "
                    "(npm install -g @anthropic-ai/claude-code)"
                )
            else:
                error_msg += f"Error: {e.stderr}"
            raise RuntimeError(error_msg) from e

    def run_claude_code(
        self,
        prompt: str,
        model: str,
        max_turns: int = 30,
        tools: list[str] | None = None,
        include_user_context: bool = True,
    ) -> tuple[str, str, int]:
        """
        Run Claude Code CLI inside the Docker container.

        Args:
            prompt: The user prompt to process
            model: Model identifier (e.g., "claude-sonnet-4-6")
            max_turns: Maximum number of conversation turns (default: 30)
            tools: Tool names to allow (None: unrestricted, []: no tools)
            include_user_context: Load Claude Code settings in the container

        Returns:
            Tuple of (stdout, stderr, exit_code)
        """
        if not self.container_id:
            self.start_container()

        assert self.container_id is not None

        cmd_parts = [
            "claude",
            "-p",
            prompt,
            "--output-format",
            "json",
            "--model",
            model,
            "--max-turns",
            str(max_turns),
            *claude_code_tool_args(tools, include_user_context),
        ]

        command = shlex.join(cmd_parts)

        start = time.time()
        print("\n--- Start of Claude Code execution (Docker) ---")
        print(f"Model: {model}")
        print(
            f"Prompt: {prompt[:100]}..." if len(prompt) > 100 else f"Prompt: {prompt}"
        )

        p = subprocess.Popen(
            [
                "docker",
                "exec",
                "-i",
                "-w",
                self.working_dir,
                self.container_id,
                "/bin/bash",
                "-c",
                command,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        timed_out = False
        try:
            # Use communicate() to read both pipes concurrently, avoiding the
            # deadlock that sequential readline() causes when one pipe's buffer
            # fills while the other is blocked waiting for data.
            stdout_full, stderr_full = p.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            print(f"Timeout after {self.timeout}s!")
            timed_out = True
            p.kill()
            if self.container_id:
                try:
                    subprocess.run(
                        ["docker", "stop", self.container_id],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                except subprocess.TimeoutExpired:
                    pass  # best-effort; cleanup() will handle removal
            stdout_full, stderr_full = p.communicate()

        if stdout_full:
            print(stdout_full, end="")
        if stderr_full:
            print(stderr_full, end="")

        duration = time.time() - start
        print(f"--- Finished Claude Code execution (Docker) in {duration:.1f}s ---\n")

        if timed_out:
            raise subprocess.TimeoutExpired(
                cmd="docker exec claude -p ...", timeout=self.timeout
            )

        assert p.returncode is not None
        return stdout_full, stderr_full, p.returncode
