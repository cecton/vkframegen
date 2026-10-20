pub mod config;
pub mod devctx;
pub mod fgi;
pub mod hooks;
pub mod layer;
pub mod log;
pub mod mini;
pub mod swapctx;

/// Library constructor (reference `main.cpp` ctor): read env config once at
/// load time so logging is available before the first hook is entered.
/// Inert cost is the few env-var reads of `Config::from_env` plus the OnceLock
/// store — no file open (log::init only touches the filesystem when
/// `VKFRAMEGEN_LOG` is set).
#[used]
#[unsafe(link_section = ".init_array")]
static INIT_ARRAY: unsafe extern "C" fn() = {
    unsafe extern "C" fn ctor() {
        crate::layer::read();
    }
    ctor
};
