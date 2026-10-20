use std::cell::Cell;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

pub static LOG: OnceLock<Option<LogState>> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    fn as_str(self) -> &'static str {
        match self {
            Level::Trace => "trace",
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Error => "error",
        }
    }
}

pub struct LogState {
    pub file: Option<File>,
    pub level: Level,
}

pub fn passes(got: Level, want: Level) -> bool {
    got >= want
}

fn parse_level(raw: &str) -> Option<Level> {
    if raw.eq_ignore_ascii_case("trace") {
        Some(Level::Trace)
    } else if raw.eq_ignore_ascii_case("debug") {
        Some(Level::Debug)
    } else if raw.eq_ignore_ascii_case("info") {
        Some(Level::Info)
    } else if raw.eq_ignore_ascii_case("warn") {
        Some(Level::Warn)
    } else if raw.eq_ignore_ascii_case("error") {
        Some(Level::Error)
    } else {
        None
    }
}

pub fn init() {
    let level = std::env::var("VKFRAMEGEN_LOG_LEVEL")
        .ok()
        .and_then(|s| parse_level(&s))
        .unwrap_or(Level::Info);
    let file = match std::env::var("VKFRAMEGEN_LOG") {
        Ok(path) => match OpenOptions::new().append(true).create(true).open(&path) {
            Ok(f) => Some(f),
            Err(e) => {
                let _ = writeln!(
                    std::io::stderr(),
                    "vkframegen: VKFRAMEGEN_LOG={path} open failed: {e:?}"
                );
                None
            }
        },
        Err(_) => None,
    };
    let _ = LOG.set(Some(LogState { file, level }));
}

thread_local! {
    /// OS thread id of the calling thread, 0 until its first log line.
    static TID: Cell<libc::pid_t> = const { Cell::new(0) };
}

/// OS thread id of the calling thread, the one `/proc/<pid>/task`, `top -H`
/// and gdb's `LWP` show (not the thread id prefixing wine's debug output,
/// which wineserver allocates itself). Fetched once per thread and cached; the
/// unsafe entry is logged on that first fetch, after the cache is set so
/// the log line it emits does not fetch again.
fn os_tid() -> libc::pid_t {
    let cached = TID.with(Cell::get);
    if cached != 0 {
        return cached;
    }
    // invariant: gettid takes no arguments and cannot fail
    let tid = unsafe { libc::gettid() };
    TID.with(|c| c.set(tid));
    write(
        Level::Debug,
        format_args!("log: unsafe entry: gettid (thread id {tid} cached for this thread)"),
    );
    tid
}

pub fn write(level: Level, args: std::fmt::Arguments<'_>) {
    let (threshold, file) = match LOG.get() {
        Some(Some(state)) => (state.level, state.file.as_ref()),
        _ => (Level::Info, None),
    };
    if !passes(level, threshold) {
        return;
    }
    let tid = os_tid();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let line = format!(
        "[{}.{:03}s] [tid {tid}] [{}] {args}",
        now.as_secs(),
        now.subsec_millis(),
        level.as_str()
    );
    let _ = writeln!(std::io::stderr(), "{line}");
    if let Some(file) = file {
        let mut f: &File = file;
        let _ = writeln!(f, "{line}");
    }
}

#[macro_export]
macro_rules! log_trace {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Trace, format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! log_debug {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Debug, format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! log_info {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Info, format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! log_warn {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Warn, format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! log_error {
    ($($arg:tt)*) => {
        $crate::log::write($crate::log::Level::Error, format_args!($($arg)*))
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_filter() {
        assert!(passes(Level::Info, Level::Info));
        assert!(!passes(Level::Debug, Level::Info));
        assert!(passes(Level::Error, Level::Warn));
        assert!(!passes(Level::Warn, Level::Error));
    }
}
