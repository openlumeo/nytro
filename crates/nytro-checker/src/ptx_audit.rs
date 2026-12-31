//! Static PTX stack audit: rejects per-thread `.local` memory in emitted PTX.
//!
//! Proves that the PTX *text* declares no `.local` storage, performs no `.local` access, and uses
//! no construct needing an ABI stack (`call`, `.func`, `alloca`, `stacksave`, `stackrestore`).
//! It does NOT cover registers that `ptxas` / the driver JIT may later spill to local memory
//! (for example under a tight `.maxnreg`); the runtime reports that size separately.

use crate::MAX_PYVIR_BYTES;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PtxStackAudit {
    /// Every `.entry` name, in source order.
    pub entries: Vec<String>,
    /// Entries using `.local` / ABI stack. Module-scope uses are recorded as `""`.
    pub local_entries: Vec<String>,
}

/// Classifies every PTX entry. Malformed text (unterminated comment/string, unbalanced braces) fails closed.
pub fn audit_ptx_stack(ptx: &str) -> Result<PtxStackAudit, String> {
    if ptx.len() > MAX_PYVIR_BYTES {
        return Err("PTX_AUDIT: input exceeds size cap".into());
    }
    let (b, mut i) = (ptx.as_bytes(), 0usize);
    let (mut depth, mut cur, mut want_name) = (0usize, String::new(), false);
    let mut out = PtxStackAudit::default();
    let is_word = |c: u8| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$' | b'%' | b'.');
    while i < b.len() {
        let rest = &b[i..];
        if rest.starts_with(b"//") {
            i += rest.iter().position(|&c| c == b'\n').unwrap_or(rest.len());
        } else if rest.starts_with(b"/*") {
            let end = rest[2..].windows(2).position(|w| w == b"*/");
            i += end.ok_or("PTX_AUDIT: unterminated comment")? + 4;
        } else if b[i] == b'"' {
            let end = rest[1..].iter().position(|&c| c == b'"');
            i += end.ok_or("PTX_AUDIT: unterminated string")? + 2;
        } else if is_word(b[i]) {
            let n = rest.iter().position(|&c| !is_word(c)).unwrap_or(rest.len());
            let word = std::str::from_utf8(&rest[..n]).map_err(|e| e.to_string())?;
            i += n;
            if want_name {
                cur = word.to_string();
                out.entries.push(cur.clone());
                want_name = false;
                continue;
            }
            want_name = word == ".entry";
            let stack = word.split('.').skip(1).any(|p| p == "local" || p == "func")
                || matches!(word.split('.').next(), Some("call" | "alloca" | "stacksave" | "stackrestore"));
            if stack && !out.local_entries.contains(&cur) {
                out.local_entries.push(cur.clone());
            }
        } else {
            match b[i] {
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.checked_sub(1).ok_or("PTX_AUDIT: unbalanced braces")?;
                    if depth == 0 {
                        cur.clear();
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    if depth != 0 || want_name {
        return Err("PTX_AUDIT: truncated PTX".into());
    }
    Ok(out)
}

/// Fails closed unless every `.local`-using entry is named in `opted_out`.
pub fn require_zero_local_stack(ptx: &str, opted_out: &[&str]) -> Result<PtxStackAudit, String> {
    let audit = audit_ptx_stack(ptx)?;
    match audit.local_entries.iter().find(|e| !opted_out.contains(&e.as_str())) {
        Some(e) => Err(format!("PTX_LOCAL_STACK: entry `{e}` uses `.local` / ABI stack without opt-out")),
        None => Ok(audit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, body: &str) -> String {
        format!(".version 8.0\n.visible .entry {name}(\n .param .u64 p0\n) .maxnreg 64 {{\n{body}\n ret;\n}}\n")
    }

    #[test]
    fn clean_ptx_is_proved_and_comments_strings_and_lookalikes_are_ignored() {
        let p = entry("k", "// st.local.f32\n/* .local */ .pragma \".local\";\n .reg .f32 local, %local;\n ld.global.f32 local, [%rd1];");
        let a = require_zero_local_stack(&p, &[]).expect("clean");
        assert_eq!((a.entries.len(), a.local_entries.len()), (1, 0));
    }

    #[test]
    fn every_local_stack_form_fails_closed() {
        for bad in [
            ".local .align 8 .b8 depot[64];", "ld.local.f32 %f1, [%rd1];", "st.local.f32 [%rd1], %f1;",
            "st.volatile.local.u32 [%rd1], %r1;", "ld/**/.local.f32 %f1, [%rd1];", "cvta.to.local.u64 %rd1, %rd2;",
            "alloca.u64 %rd1, 64;", "stacksave.u64 %rd1;", "stackrestore.u64 %rd1;", "call.uni foo;",
        ] {
            let p = entry("good", "") + &entry("bad", bad);
            let e = require_zero_local_stack(&p, &["good"]).expect_err(bad);
            assert!(e.contains("`bad`"), "{bad}: {e}");
        }
    }

    #[test]
    fn opt_out_is_per_entry_and_never_covers_module_scope_or_functions() {
        let l = ".local .b8 x[8];";
        assert!(require_zero_local_stack(&entry("a", l), &["a"]).is_ok());
        assert!(require_zero_local_stack(&(entry("a", l) + &entry("b", l)), &["a"]).is_err());
        assert!(require_zero_local_stack(&(entry("a", l) + l), &["a"]).is_err());
        assert!(require_zero_local_stack(&(entry("a", l) + ".func f() { ret; }"), &["a"]).is_err());
    }

    #[test]
    fn malformed_ptx_fails_closed() {
        for bad in ["/* open", ".pragma \"open", ".entry k() {", "}", ".visible .entry"] {
            assert!(audit_ptx_stack(bad).is_err(), "{bad}");
        }
    }
}
