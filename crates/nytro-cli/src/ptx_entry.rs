//! Post-emission PTX entry transforms shared by every CUDA emitter.
//!
//! - Optional `.maxntid` / `.minnctapersm` / `.maxnreg` occupancy directives ([`CudaTuning`]).
//! - Programmatic Dependent Launch patch points ([`PdlPatch`]). A PDL-launched kernel may start
//!   before its predecessor's writes are visible, so it MUST execute `griddepcontrol.wait` before
//!   touching memory. The patch inserts that wait ahead of the first instruction of every entry
//!   and retargets the module to `sm_90`; the runtime only sets the PDL launch attribute on
//!   modules loaded from patched text.

use std::env;

/// Largest block any generated dispatcher launches; `.maxntid` below this would fail at launch.
pub const MAX_LAUNCH_BLOCK_THREADS: u32 = 256;
pub const PDL_WAIT: &str = "griddepcontrol.wait;\n    ";

/// Optional launch hints. They never change the `PyVIR` or its certificate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaTuning {
    pub maxnreg: Option<u32>,
    pub maxntid: Option<[u32; 3]>,
    pub minnctapersm: Option<u32>,
    /// Build-time default for PDL; `NYTRO_CUDA_PDL=0|1` overrides it at run time.
    pub pdl: bool,
}

impl CudaTuning {
    /// Reads `NYTRO_CUDA_{MAXNREG,MAXNTID,MINNCTAPERSM,PDL_DEFAULT}`; malformed values are errors.
    pub fn from_env() -> Result<Self, String> {
        Self::parse(|k| env::var(k).ok().filter(|v| !v.trim().is_empty()))
    }

    fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let int = |k: &str, v: &str| {
            v.trim().parse::<u32>().map_err(|_| format!("CUDA_TUNING: {k}=`{v}` is not an unsigned integer"))
        };
        let ranged = |k: &str, lo: u32, hi: u32| match get(k) {
            None => Ok(None),
            Some(v) => match int(k, &v)? {
                n if (lo..=hi).contains(&n) => Ok(Some(n)),
                n => Err(format!("CUDA_TUNING: {k}={n} outside [{lo}, {hi}]")),
            },
        };
        let maxntid = match get("NYTRO_CUDA_MAXNTID") {
            None => None,
            Some(v) => {
                let dims = v.split(',').map(|d| int("NYTRO_CUDA_MAXNTID", d)).collect::<Result<Vec<_>, _>>()?;
                let total = dims.iter().fold(1u64, |t, &d| t.saturating_mul(u64::from(d)));
                if dims.len() > 3 || !(u64::from(MAX_LAUNCH_BLOCK_THREADS)..=1024).contains(&total) {
                    return Err(format!(
                        "CUDA_TUNING: NYTRO_CUDA_MAXNTID=`{v}` must be 1-3 extents whose product is in [{MAX_LAUNCH_BLOCK_THREADS}, 1024]"
                    ));
                }
                Some([dims[0], *dims.get(1).unwrap_or(&1), *dims.get(2).unwrap_or(&1)])
            }
        };
        let pdl = match get("NYTRO_CUDA_PDL_DEFAULT").as_deref() {
            None | Some("0") => false,
            Some("1") => true,
            Some(v) => return Err(format!("CUDA_TUNING: NYTRO_CUDA_PDL_DEFAULT=`{v}` must be 0 or 1")),
        };
        Ok(Self {
            maxnreg: ranged("NYTRO_CUDA_MAXNREG", 16, 255)?,
            maxntid,
            minnctapersm: ranged("NYTRO_CUDA_MINNCTAPERSM", 1, 32)?,
            pdl,
        })
    }

    /// PTX directive text placed between an entry's parameter list and its body.
    /// `.minnctapersm` is only honoured next to `.maxntid`, so one is supplied when absent.
    pub fn directives(&self) -> String {
        let mut d = Vec::new();
        let ntid = self.maxntid.or(self.minnctapersm.map(|_| [MAX_LAUNCH_BLOCK_THREADS, 1, 1]));
        if let Some([x, y, z]) = ntid {
            d.push(format!(".maxntid {x}, {y}, {z}"));
        }
        if let Some(n) = self.minnctapersm {
            d.push(format!(".minnctapersm {n}"));
        }
        if let Some(n) = self.maxnreg {
            d.push(format!(".maxnreg {n}"));
        }
        d.join(" ")
    }

    /// Adds the directives to every entry. Without any hint the text is returned byte-identical.
    pub fn annotate(&self, ptx: &str) -> Result<String, String> {
        let d = self.directives();
        if d.is_empty() {
            return Ok(ptx.to_string());
        }
        let bodies = entry_bodies(ptx)?;
        if bodies.iter().any(|&open| !ptx[..open].trim_end().ends_with(')')) {
            return Err("PTX_ENTRY: entry already carries directives".into());
        }
        Ok(splice(ptx, &bodies, &format!("{d} ")))
    }
}

/// Byte offset of the `{` opening each `.entry` body.
fn entry_bodies(ptx: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for (at, _) in ptx.match_indices(".visible .entry ") {
        let close = ptx[at..].find(')').ok_or("PTX_ENTRY: missing parameter list")? + at;
        let open = close + 1 + ptx[close + 1..].find('{').ok_or("PTX_ENTRY: missing body")?;
        out.push(open);
    }
    Ok(out)
}

fn splice(ptx: &str, at: &[usize], text: &str) -> String {
    let mut out = String::with_capacity(ptx.len() + at.len() * text.len());
    let mut prev = 0;
    for &p in at {
        out.push_str(&ptx[prev..p]);
        out.push_str(text);
        prev = p;
    }
    out.push_str(&ptx[prev..]);
    out
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PdlPatch {
    /// Offsets (ascending) at which [`PDL_WAIT`] is inserted, one per entry.
    pub waits: Vec<usize>,
    /// Offset of the two digits in `.target sm_NN` to overwrite with `90`; `None` for `sm_90a`.
    pub target: Option<usize>,
}

impl PdlPatch {
    pub fn compute(ptx: &str) -> Result<Self, String> {
        let tag = ".target sm_";
        let t = ptx.find(tag).ok_or("PTX_PDL: missing .target")? + tag.len();
        let target = match ptx[t..].lines().next() {
            Some("80" | "89") => Some(t),
            Some("90a") => None,
            other => return Err(format!("PTX_PDL: unsupported target {other:?}")),
        };
        let mut waits = Vec::new();
        for open in entry_bodies(ptx)? {
            let mut p = open + 1;
            // Skip declarations (`.reg ...;`, `.shared ...;`) and comments up to the first instruction.
            loop {
                p += ptx[p..].len() - ptx[p..].trim_start().len();
                let stop = if ptx[p..].starts_with("//") {
                    '\n'
                } else if ptx[p..].starts_with('.') {
                    ';'
                } else {
                    break;
                };
                p += ptx[p..].find(stop).ok_or("PTX_PDL: truncated body")? + 1;
            }
            waits.push(p);
        }
        Ok(Self { waits, target })
    }

    /// Reference implementation of the splice performed by `pyr_cuda_pdl_text` in the C runtime.
    pub fn apply(&self, ptx: &str) -> String {
        let mut s = ptx.to_string();
        if let Some(t) = self.target {
            s.replace_range(t..t + 2, "90");
        }
        splice(&s, &self.waits, PDL_WAIT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PTX: &str = ".version 8.0\n.target sm_80\n.address_size 64\n\n\
        .visible .entry a(\n    .param .u64 p0\n) {\n    .reg .b64 %rd<4>; .reg .f32 %f1;\n    // note\n    .shared .align 8 .b8 s[64];\n    ld.param.u64 %rd1, [p0];\n    ret;\n}\n\
        .visible .entry b(\n    .param .u64 p0\n) {\nL0:\n    ret;\n}\n";

    fn tuning(kv: &[(&str, &str)]) -> Result<CudaTuning, String> {
        CudaTuning::parse(|k| kv.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()))
    }

    #[test]
    fn no_hints_leave_ptx_byte_identical() {
        assert_eq!(tuning(&[]).unwrap().annotate(PTX).unwrap(), PTX);
    }

    #[test]
    fn hints_are_emitted_on_every_entry() {
        let t = tuning(&[("NYTRO_CUDA_MAXNREG", "64"), ("NYTRO_CUDA_MINNCTAPERSM", "4")]).unwrap();
        let p = t.annotate(PTX).unwrap();
        assert_eq!(p.matches(") .maxntid 256, 1, 1 .minnctapersm 4 .maxnreg 64 {").count(), 2);
        let t = tuning(&[("NYTRO_CUDA_MAXNTID", "16,16,2")]).unwrap();
        assert_eq!(t.directives(), ".maxntid 16, 16, 2");
        assert!(t.annotate(&p).is_err(), "double annotation must be rejected");
    }

    #[test]
    fn invalid_hints_are_rejected() {
        for (k, v) in [
            ("NYTRO_CUDA_MAXNREG", "0"), ("NYTRO_CUDA_MAXNREG", "300"), ("NYTRO_CUDA_MAXNREG", "x"),
            ("NYTRO_CUDA_MINNCTAPERSM", "0"), ("NYTRO_CUDA_MAXNTID", "128"), ("NYTRO_CUDA_MAXNTID", "4096"),
            ("NYTRO_CUDA_MAXNTID", "8,8,8,8"), ("NYTRO_CUDA_MAXNTID", "0,256"), ("NYTRO_CUDA_PDL_DEFAULT", "yes"),
        ] {
            assert!(tuning(&[(k, v)]).is_err(), "{k}={v}");
        }
    }

    #[test]
    fn pdl_patch_waits_before_the_first_instruction_of_every_entry() {
        let p = PdlPatch::compute(PTX).unwrap().apply(PTX);
        assert!(p.contains(".target sm_90\n"));
        assert!(p.contains("s[64];\n    griddepcontrol.wait;\n    ld.param.u64"));
        assert!(p.contains("{\ngriddepcontrol.wait;\n    L0:"));
        assert!(PdlPatch::compute(&PTX.replace("sm_80", "sm_70")).is_err());
    }
}
