//! Ask macOS from the desktop app that owns the prompt.

#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ComputerPermission {
    ScreenRecording,
    Accessibility,
}

#[tauri::command]
pub(crate) fn request_computer_permission(permission: ComputerPermission) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        request_macos_permission(permission)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = permission;
        Err("Computer permissions are managed on the Mac running gptme".into())
    }
}

#[cfg(target_os = "macos")]
fn request_macos_permission(permission: ComputerPermission) -> Result<(), String> {
    use std::{ffi::c_void, ptr};

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        static kAXTrustedCheckOptionPrompt: *const c_void;
        fn AXIsProcessTrustedWithOptions(options: *const c_void) -> u8;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFBooleanTrue: *const c_void;
        // Only the address of this exported callback table is used.
        static kCFTypeDictionaryKeyCallBacks: u8;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            count: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> *const c_void;
        fn CFRelease(value: *const c_void);
    }

    // Framework constants have process lifetime. The dictionary is owned by
    // this call and released once after the synchronous AX API returns.
    unsafe {
        match permission {
            ComputerPermission::ScreenRecording => {
                return request_screen_recording();
            }
            ComputerPermission::Accessibility => {
                let options = CFDictionaryCreate(
                    ptr::null(),
                    &kAXTrustedCheckOptionPrompt,
                    &kCFBooleanTrue,
                    1,
                    ptr::addr_of!(kCFTypeDictionaryKeyCallBacks).cast(),
                    ptr::null(),
                );
                if options.is_null() {
                    return Err("Could not prepare the Accessibility request".into());
                }
                AXIsProcessTrustedWithOptions(options);
                CFRelease(options);
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn request_screen_recording() -> Result<(), String> {
    use std::ffi::{c_char, c_int, c_void};

    extern "C" {
        fn dlopen(name: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    const RTLD_LAZY: c_int = 1;
    unsafe {
        let framework = dlopen(
            c"/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics".as_ptr(),
            RTLD_LAZY,
        );
        if framework.is_null() {
            return Err("CoreGraphics permission API is unavailable".into());
        }
        // The request symbol was introduced in macOS 10.15. Resolve it
        // at use time so older systems can still launch the desktop app.
        let symbol = dlsym(framework, c"CGRequestScreenCaptureAccess".as_ptr());
        if !symbol.is_null() {
            let request: unsafe extern "C" fn() -> bool = std::mem::transmute(symbol);
            request();
        }
        dlclose(framework);
        if symbol.is_null() {
            return Err("Screen Recording request API is unavailable".into());
        }
    }
    Ok(())
}
