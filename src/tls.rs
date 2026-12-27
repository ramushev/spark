//! Which certificates Spark's own HTTPS requests trust.

use ureq::tls::{RootCerts, TlsConfig};

/// Windows and macOS: what the system trusts, so that downloads also work behind an antivirus or a company proxy
/// that signs connections with its own root. Elsewhere: the roots built into Spark, as a small container may have
/// none of its own.
pub fn config() -> TlsConfig {
    let roots = if cfg!(any(windows, target_os = "macos")) {
        RootCerts::PlatformVerifier
    } else {
        RootCerts::WebPki
    };
    TlsConfig::builder().root_certs(roots).build()
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "needs the network"]
    fn github_is_trusted() {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .tls_config(super::config())
            .build()
            .into();
        agent.get("https://github.com").call().unwrap();
    }
}
