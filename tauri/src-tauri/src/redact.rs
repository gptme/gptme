//! Keep sign-in secrets out of log files.
//!
//! The `gptme://` sign-in callback carries the auth code in its query string,
//! and log files outlive the session, so URLs are logged without it.

/// Render a URL without its query string or fragment.
pub(crate) fn url(u: &url::Url) -> String {
    let mut shown = u.clone();
    let had_secret = shown.query().is_some() || shown.fragment().is_some();
    shown.set_query(None);
    shown.set_fragment(None);
    let _ = shown.set_password(None);
    if had_secret {
        format!("{}?<redacted>", shown)
    } else {
        shown.to_string()
    }
}

/// Like [`url`] for a raw argv entry, removing query/fragment suffixes even
/// when the entry cannot be parsed as a URL.
fn entry(raw: &str) -> String {
    match url::Url::parse(raw) {
        Ok(parsed) => url(&parsed),
        Err(_) => match raw.find(['?', '#']) {
            Some(i) => format!("{}?<redacted>", &raw[..i]),
            None => raw.to_string(),
        },
    }
}

/// Redact every entry of a command line.
pub(crate) fn args(argv: &[String]) -> Vec<String> {
    argv.iter().map(|a| entry(a)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_url_drops_query_and_fragment() {
        let parsed =
            url::Url::parse("gptme://auth/callback?code=s3cr3t&state=xyz#frag-s3cr3t").unwrap();
        let shown = url(&parsed);
        assert_eq!(shown, "gptme://auth/callback?<redacted>");
        assert!(!shown.contains("s3cr3t"));
    }

    #[test]
    fn test_url_without_secret_is_unchanged() {
        let parsed = url::Url::parse("gptme://auth/callback").unwrap();
        assert_eq!(url(&parsed), "gptme://auth/callback");
    }

    #[test]
    fn test_args_redacts_suffixes_without_url_parsing() {
        let argv = vec![
            "notes?draft=example".to_string(),
            "notes#example".to_string(),
        ];
        assert_eq!(args(&argv), vec!["notes?<redacted>", "notes?<redacted>"]);
    }

    #[test]
    fn test_args_redacts_only_urls() {
        let argv = vec![
            "/usr/bin/gptme-desktop".to_string(),
            "--flag".to_string(),
            "gptme://auth/callback?code=s3cr3t".to_string(),
        ];
        let shown = args(&argv);
        assert_eq!(shown[0], "/usr/bin/gptme-desktop");
        assert_eq!(shown[1], "--flag");
        assert_eq!(shown[2], "gptme://auth/callback?<redacted>");
    }
}
