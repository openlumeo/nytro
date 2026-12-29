use nytro_checker::{PyvirInput, sha256::sha256_hex};
use std::io::{self, Read, Write};

include!(concat!(env!("OUT_DIR"), "/pins.rs"));

unsafe extern "C" {
    fn receipt_scan_literal(buf: *const u8, len: usize, out: *mut i64) -> i32;
    fn receipt_scan_supplementary(buf: *const u8, len: usize, out: *mut i64) -> i32;
    fn receipt_scan_pyvir_sha256() -> *const std::ffi::c_char;
    fn pipe2(fds: *mut i32, flags: i32) -> i32;
    fn fork() -> i32;
    #[link_name = "write"]
    fn c_write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
    #[link_name = "read"]
    fn c_read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
    fn close(fd: i32) -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
    fn syscall(number: i64, ...) -> i64;
    fn signal(number: i32, handler: usize) -> usize;
    fn _exit(status: i32) -> !;
    fn sched_getcpu() -> i32;
    fn sched_getaffinity(pid: i32, size: usize, mask: *mut std::ffi::c_void) -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const std::ffi::c_void) -> i32;
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

fn gate() -> Result<(), String> {
    if sha256_hex(MANIFEST) != MANIFEST_SHA
        || sha256_hex(PYVIR) != PYVIR_SHA
        || sha256_hex(CERT) != CERT_SHA
    {
        return Err("embedded descriptor or proof digest mismatch".into());
    }
    let manifest = std::str::from_utf8(MANIFEST).map_err(|_| "descriptor encoding")?;
    if !manifest.contains("\"obligations_verified\": 6")
        || !manifest.contains("\"functions_verified\":")
        || !manifest.contains("\"literal\"")
        || !manifest.contains("\"supplementary\"")
        || !manifest.contains(&format!("\"sha256\": \"{STATIC_SHA}\""))
    {
        return Err("descriptor fields mismatch".into());
    }
    let pyvir = std::str::from_utf8(PYVIR).map_err(|_| "PyVIR encoding")?;
    let cert = std::str::from_utf8(CERT).map_err(|_| "certificate encoding")?;
    let report = PyvirInput::new(pyvir)
        .verify_certificate(cert)
        .map_err(|e| e.to_string())?;
    if report.module_name != "receipt_scan"
        || report.functions_checked != 2
        || report.obligations_checked != 6
        || !report.pyvir_binding_verified
        || !report.completeness_audited
        || !report.semantic_witnesses_bound
    {
        return Err("checker report mismatch".into());
    }
    let kernel_digest = unsafe { std::ffi::CStr::from_ptr(receipt_scan_pyvir_sha256()) }
        .to_str()
        .map_err(|_| "kernel digest encoding")?;
    if kernel_digest != PYVIR_SHA {
        return Err("linked kernel binding mismatch".into());
    }
    Ok(())
}

fn call(which: usize, bytes: &[u8]) -> Result<i64, String> {
    let mut output = -9i64;
    let status = unsafe {
        if which == 0 {
            receipt_scan_literal(bytes.as_ptr(), bytes.len(), &mut output)
        } else {
            receipt_scan_supplementary(bytes.as_ptr(), bytes.len(), &mut output)
        }
    };
    if status != 0 {
        return Err(format!("kernel status {status}"));
    }
    Ok(output)
}

fn parity() -> Result<(), String> {
    let cafe = "café".as_bytes().to_vec();
    let bmp = "\u{ffff}".as_bytes().to_vec();
    let astral = "\u{10000}".as_bytes().to_vec();
    let mut emoji_front = "😀".as_bytes().to_vec();
    emoji_front.extend(std::iter::repeat_n(b'a', 4095));
    let mut emoji_end = vec![b'a'; 4095];
    emoji_end.extend_from_slice("😀".as_bytes());
    let checks: [(&[u8], i64); 14] = [
        (b"hello", 1),
        (b"", 1),
        (b"\0", 0),
        (b"\x1f", 0),
        (b" ", 1),
        (b"~", 1),
        (b"\x7f", 0),
        (b"\x80", 1),
        (&cafe, 1),
        (&[], 0),
        (&bmp, 0),
        (&astral, 1),
        (&emoji_front, 1),
        (&emoji_end, 1),
    ];
    for (index, (bytes, expected)) in checks.iter().enumerate() {
        let function = usize::from(index >= 9);
        if call(function, bytes)? != *expected {
            return Err(format!("parity mismatch at case {index}"));
        }
    }
    Ok(())
}

fn write_fd(fd: i32, bytes: &[u8]) -> bool {
    unsafe { c_write(fd, bytes.as_ptr().cast(), bytes.len()) == bytes.len() as isize }
}

const CPU_MASK_BYTES: usize = 128;

struct AffinityGuard {
    original: [u64; 16],
    active: bool,
}
impl AffinityGuard {
    fn pin_to_current_cpu() -> Result<Self, String> {
        let mut original = [0u64; 16];
        if unsafe { sched_getaffinity(0, CPU_MASK_BYTES, original.as_mut_ptr().cast()) } != 0 {
            return Err("sched_getaffinity failed".into());
        }
        let cpu = unsafe { sched_getcpu() };
        if cpu < 0 || cpu >= 1024 {
            return Err("sched_getcpu returned invalid CPU".into());
        }
        let mut one_cpu = [0u64; 16];
        one_cpu[cpu as usize / 64] = 1u64 << (cpu as usize % 64);
        if unsafe { sched_setaffinity(0, CPU_MASK_BYTES, one_cpu.as_ptr().cast()) } != 0 {
            return Err("sched_setaffinity pin failed".into());
        }
        Ok(Self {
            original,
            active: true,
        })
    }

    fn restore(&mut self) -> Result<(), String> {
        if self.active {
            if unsafe { sched_setaffinity(0, CPU_MASK_BYTES, self.original.as_ptr().cast()) } != 0 {
                return Err("sched_setaffinity restore failed".into());
            }
            self.active = false;
        }
        Ok(())
    }
}
impl Drop for AffinityGuard {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

struct SigchldGuard {
    previous: usize,
    active: bool,
}
impl SigchldGuard {
    fn default_for_wait() -> Result<Self, String> {
        let previous = unsafe { signal(17, 0) };
        if previous == usize::MAX {
            return Err("could not read SIGCHLD disposition".into());
        }
        Ok(Self {
            previous,
            active: true,
        })
    }
    fn restore(&mut self) -> Result<(), String> {
        if self.active {
            if unsafe { signal(17, self.previous) } == usize::MAX {
                return Err("could not restore SIGCHLD disposition".into());
            }
            self.active = false;
        }
        Ok(())
    }
}
impl Drop for SigchldGuard {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

fn read_strict_receipt(fd: i32) -> Result<(), String> {
    const EXPECTED: &[u8; 18] = b"CHECKED:2:6:1:1:1\n";
    let mut receipt = [0u8; 18];
    let mut received = 0;
    while received < receipt.len() {
        let count = unsafe {
            c_read(
                fd,
                receipt[received..].as_mut_ptr().cast(),
                receipt.len() - received,
            )
        };
        if count <= 0 {
            return Err("checker receipt was truncated".into());
        }
        received += count as usize;
    }
    if &receipt != EXPECTED {
        return Err("checker receipt mismatch".into());
    }
    let mut extra = [0u8; 1];
    if unsafe { c_read(fd, extra.as_mut_ptr().cast(), 1) } != 0 {
        return Err("checker receipt had extra bytes or no EOF".into());
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    if arguments.is_empty() {
        isolated_gate()?;
        if call(0, b"")? != 1 || call(1, b"")? != 0 {
            return Err("callable smoke failed".into());
        }
        let mut stdout = io::stdout().lock();
        stdout.write_all(b"READY\n").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        parity()?;
        stdout.write_all(b"DONE 14\n").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }
    if arguments.as_slice() == ["--scan"] {
        isolated_gate()?;
        let mut input = Vec::new();
        io::stdin()
            .take(1_048_577)
            .read_to_end(&mut input)
            .map_err(|e| e.to_string())?;
        if input.len() > 1_048_576 {
            return Err("input exceeds 1 MiB".into());
        }
        println!(
            "literal={} supplementary={}",
            call(0, &input)?,
            call(1, &input)?
        );
        return Ok(());
    }
    Err("usage: abirun [--scan]".into())
}

fn isolated_gate() -> Result<(), String> {
    let mut receipts = [0; 2];
    const O_NONBLOCK_CLOEXEC: i32 = 0x800 | 0x80000;
    if unsafe { pipe2(receipts.as_mut_ptr(), O_NONBLOCK_CLOEXEC) } < 0 {
        return Err("pipe2 failed".into());
    }
    let mut signal_guard = match SigchldGuard::default_for_wait() {
        Ok(g) => g,
        Err(e) => {
            unsafe {
                close(receipts[0]);
                close(receipts[1]);
            }
            return Err(e);
        }
    };
    let mut affinity_guard = match AffinityGuard::pin_to_current_cpu() {
        Ok(g) => g,
        Err(e) => {
            unsafe {
                close(receipts[0]);
                close(receipts[1]);
            }
            return Err(e);
        }
    };
    let pid = unsafe { fork() };
    if pid < 0 {
        unsafe {
            close(receipts[0]);
            close(receipts[1]);
        }
        return Err("fork failed".into());
    }
    if pid == 0 {
        unsafe {
            close(receipts[0]);
        }
        let keep = receipts[1] as u32;
        if (keep > 0 && unsafe { syscall(436, 0u32, keep - 1, 0u32) } != 0)
            || (keep < u32::MAX && unsafe { syscall(436, keep + 1, u32::MAX, 0u32) } != 0)
        {
            unsafe {
                _exit(23);
            }
        }
        if gate().is_err() {
            unsafe {
                _exit(21);
            }
        }
        if !write_fd(receipts[1], b"CHECKED:2:6:1:1:1\n") {
            unsafe {
                _exit(22);
            }
        }
        unsafe {
            close(receipts[1]);
            _exit(0);
        }
    }
    unsafe {
        close(receipts[1]);
    }
    if let Err(e) = affinity_guard.restore() {
        unsafe {
            kill(pid, 9);
            close(receipts[0]);
            let mut s = 0;
            waitpid(pid, &mut s, 0);
        }
        return Err(e);
    }
    let pidfd = unsafe { syscall(434, pid, 0u32) as i32 };
    if pidfd < 0 {
        unsafe {
            kill(pid, 9);
            close(receipts[0]);
            let mut s = 0;
            waitpid(pid, &mut s, 0);
        }
        return Err("pidfd_open failed".into());
    }
    let mut exited = PollFd {
        fd: pidfd,
        events: 1,
        revents: 0,
    };
    if unsafe { poll(&mut exited, 1, 2000) } <= 0 {
        unsafe {
            close(pidfd);
            close(receipts[0]);
            kill(pid, 9);
            let mut s = 0;
            waitpid(pid, &mut s, 0);
        }
        return Err("checker child exit timeout".into());
    }
    let mut status = 0;
    if unsafe { waitpid(pid, &mut status, 1) } != pid || status != 0 {
        unsafe {
            close(pidfd);
            close(receipts[0]);
        }
        return Err("checker child did not exit successfully".into());
    }
    unsafe {
        close(pidfd);
    }
    let receipt_result = read_strict_receipt(receipts[0]);
    unsafe {
        close(receipts[0]);
    }
    receipt_result?;
    signal_guard.restore()?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("rejected: {error}");
        std::process::exit(1);
    }
}
