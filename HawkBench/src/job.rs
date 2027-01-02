//! Windows closes our last job handle even on an abrupt GUI exit.
use std::{
    io,
    mem::size_of,
    os::windows::io::{FromRawHandle, OwnedHandle},
    ptr::null,
};
use windows_sys::Win32::System::JobObjects::*;

pub struct ProcessGroup {
    _owner: OwnedHandle,
}
impl ProcessGroup {
    pub fn attach(child: &tokio::process::Child) -> Result<Self, String> {
        let process = child.raw_handle().ok_or("Engine already exited")?;
        // SAFETY: the child owns its handle throughout both calls. The fresh job
        // handle is transferred to OwnedHandle exactly once, including error paths.
        unsafe {
            let raw = CreateJobObjectW(null(), null());
            if raw.is_null() {
                return Err(io::Error::last_os_error().to_string());
            }
            let owner = OwnedHandle::from_raw_handle(raw);
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if SetInformationJobObject(
                raw,
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            ) == 0
                || AssignProcessToJobObject(raw, process) == 0
            {
                return Err(format!(
                    "Cannot supervise engine: {}",
                    io::Error::last_os_error()
                ));
            }
            Ok(Self { _owner: owner })
        }
    }
}
