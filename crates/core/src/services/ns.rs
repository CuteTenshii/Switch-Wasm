//! `ns`: the title manager (installed titles, storage space), plus the DLC
//! (`aoc`), play statistics (`pdm`), play report (`prepo`) and album (`caps`)
//! services.

use super::fs::BIS_SYSTEM;
use crate::cpu::{Cpu, Mount};
use crate::Result;

/// `NsApplicationControlData`: the NACP, then up to this much icon.
const NACP_SIZE: usize = 0x4000;

const ICON_SIZE_MAX: usize = 0x20000;

/// `RequestCheckLatestUpdate`'s `IAsyncValue`.
const ASYNC_LATEST_UPDATE: &str = "ns:async-latest-update";

/// The async object of `ns:app-manager` 4042 and `ns:ecommerce` 8 and 10, whose interface is not known.
const ASYNC_UNNAMED: &str = "ns:async-unnamed";

/// The bytes a finished async object holds.
fn ns_async_value(name: &str) -> &'static [u8] {
    /// `NsLatestSystemUpdate_UpToDate`.
    const UP_TO_DATE: u8 = 0;
    match name {
        ASYNC_LATEST_UPDATE => &[UP_TO_DATE],
        _ => &[],
    }
}

impl Cpu {
    /// `(free, total)` of the `ncm::StorageId` in the request: the built-in system and user
    /// storages and the SD card; any other storage is empty.
    fn storage_space(&mut self, tls: u64) -> (u64, u64) {
        let id = self.mem.read_u8(self.ipc_request_data(tls)).unwrap_or(0);
        match id {
            3 => self.space_of(Mount::Bis(BIS_SYSTEM)),
            4 => self.space_of(Mount::Bis(30)),
            5 => self.space_of(Mount::Sd),
            _ => (0, 0),
        }
    }

    /// Register a title's `control.nacp` and icon for `GetApplicationControlData`.
    pub fn add_application_control(&mut self, application_id: u64, nacp: &[u8], icon: &[u8]) {
        let mut data = vec![0u8; NACP_SIZE];
        let n = nacp.len().min(NACP_SIZE);
        data[..n].copy_from_slice(&nacp[..n]);
        data.extend_from_slice(&icon[..icon.len().min(ICON_SIZE_MAX)]);
        self.application_controls.insert(application_id, data);
    }

    /// `ns:am2` (`IServiceGetterInterface`) and the interfaces it hands out.
    /// Nothing is installed, so record lists are empty. Before 3.0.0 `ns:am`
    /// was the application manager itself; both routes land here.
    pub(crate) fn ns_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        const CONVERT_TO_DOMAIN: u32 = 0;
        if self.ipc_is_control_request(tls) {
            return match cmd_id {
                Some(CONVERT_TO_DOMAIN) => {
                    let name = self.service_name(handle).unwrap_or("ns:am2").to_string();
                    let obj = self.alloc_domain_object();
                    self.record_domain_object(handle, obj, &name);
                    self.write_ipc_response(tls, 0, &[], &obj.to_le_bytes(), &[])
                }
                _ => self.unimplemented_command(tls, "ns:control", cmd_id),
            };
        }
        let object_id = self.ipc_domain_object_id(tls);
        let iface = if self.ipc_is_domain_request(tls) {
            self.domain_interface(handle, object_id)
                .unwrap_or("ns:am2")
                .to_string()
        } else {
            match self.service_name(handle) {
                Some(name) => name.to_string(),
                None => "ns:am2".to_string(),
            }
        };
        match iface.as_str() {
            // The getter services all share `IServiceGetterInterface`; privilege
            // is not enforced. `ns:su` is `ISystemUpdateInterface`.
            "ns:su" => match cmd_id {
                // GetBackgroundNetworkUpdateState -> u8: nothing staged.
                Some(0) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // OpenSystemUpdateControl.
                Some(1) => self.ns_reply_with_interface(tls, handle, "ns:system-update-control"),
                // NotifyExFatDriverRequired / NotifyBackgroundNetworkUpdate /
                // NotifySystemUpdateForContentDelivery / PrepareShutdown.
                Some(2) | Some(5) | Some(10) | Some(11) => {
                    self.write_ipc_response(tls, 0, &[], &[], &[])
                }
                // GetSystemUpdateNotificationEventForContentDelivery: never signalled.
                Some(9) => {
                    let h = self.alloc_event("ns:system-update", true);
                    self.write_ipc_reply(tls, 0, &[h], &[], &[], &[])
                }
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // `ISystemUpdateControl`: no update is ever downloaded, prepared or received.
            "ns:system-update-control" => match cmd_id {
                // HasDownloaded / HasPreparedCardUpdate / HasReceived -> false.
                Some(0) | Some(7) | Some(15) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // RequestCheckLatestUpdate -> (event, IAsyncValue holding a u8 LatestSystemUpdate).
                Some(1) => self.ns_reply_with_async(tls, handle, ASYNC_LATEST_UPDATE),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            ASYNC_LATEST_UPDATE | ASYNC_UNNAMED => self.ns_async_request(tls, &iface, cmd_id),
            // `IVulnerabilityManagerInterface::NeedsUpdateVulnerability` -> false.
            // The web applet aborts (2010-0221) without an answer.
            "ns:vm" if cmd_id == Some(1200) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
            "ns:am2" | "ns:ec" | "ns:rid" | "ns:rt" | "ns:web" | "ns:ro" | "ns:vm" | "ns:dev" => {
                match cmd_id {
                    // Ids from libnx's `nsGet*Interface`; 7990 is unassigned.
                    Some(7988) => self.ns_reply_with_interface(tls, handle, "ns:dynamic-rights"),
                    Some(7989) => self.ns_reply_with_interface(tls, handle, "ns:read-only-control"),
                    Some(7991) => self.ns_reply_with_interface(tls, handle, "ns:read-only-record"),
                    Some(7992) => self.ns_reply_with_interface(tls, handle, "ns:ecommerce"),
                    Some(7993) => self.ns_reply_with_interface(tls, handle, "ns:app-version"),
                    Some(7994) => self.ns_reply_with_interface(tls, handle, "ns:factory-reset"),
                    Some(7995) => self.ns_reply_with_interface(tls, handle, "ns:account-proxy"),
                    Some(7996) => self.ns_reply_with_interface(tls, handle, "ns:app-manager"),
                    Some(7997) => self.ns_reply_with_interface(tls, handle, "ns:download-task"),
                    Some(7998) => {
                        self.ns_reply_with_interface(tls, handle, "ns:content-management")
                    }
                    Some(7999) => self.ns_reply_with_interface(tls, handle, "ns:document"),
                    _ => self.unimplemented_command(tls, &iface, cmd_id),
                }
            }
            // `ns:am` is the pre-3.0.0 service, with no getter in between.
            "ns:am" | "ns:app-manager" => {
                self.ns_application_manager_request(tls, handle, &iface, cmd_id)
            }
            // `IContentManagementInterface`.
            "ns:content-management" => match cmd_id {
                // CheckSdCardMountStatus: the emulated card is always mounted.
                Some(43) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                // GetTotalSpaceSize / GetFreeSpaceSize(StorageId) -> u64, as `fsp-srv` reports them.
                Some(47) => {
                    let (_, total) = self.storage_space(tls);
                    self.write_ipc_response(tls, 0, &[], &total.to_le_bytes(), &[])
                }
                Some(48) => {
                    let (free, _) = self.storage_space(tls);
                    self.write_ipc_response(tls, 0, &[], &free.to_le_bytes(), &[])
                }
                // CountApplicationContentMeta(u64 application_id) -> 0.
                Some(600) => self.write_ipc_response(tls, 0, &[], &0u32.to_le_bytes(), &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // `IECommerceInterface`: the unnamed 20.0.0+ 8 and 10, each a Uid and a u64 in.
            "ns:ecommerce" => match cmd_id {
                Some(8) | Some(10) => self.ns_reply_with_async(tls, handle, ASYNC_UNNAMED),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // `IDownloadTaskInterface`: nothing to download.
            "ns:download-task" => match cmd_id {
                // EnableAutoCommit / DisableAutoCommit.
                Some(707) | Some(708) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // `IDynamicRightsInterface`: licence-sharing checks before launch.
            "ns:dynamic-rights" => match cmd_id {
                // HasAccountRestrictedRightsInRunningApplications -> false.
                Some(26) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // `IDocumentInterface`.
            "ns:document" => match cmd_id {
                // GetRunningApplicationProgramId(u64 process id) -> the session's root program.
                Some(92) => {
                    let id = self.processes.get(&self.root).map_or(0, |p| p.program_id);
                    self.write_ipc_response(tls, 0, &[], &id.to_le_bytes(), &[])
                }
                // ResolveApplicationContentPath(file system proxy type, program id): accepted.
                Some(23) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // `IReadOnlyApplicationControlDataInterface`.
            "ns:read-only-control" => match cmd_id {
                Some(0) => self.ns_application_control_data(tls),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            // `IReadOnlyApplicationRecordInterface`.
            "ns:read-only-record" => match cmd_id {
                // HasApplicationRecord(u64 application_id) -> false.
                Some(0) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // IsDataCorruptedResult(Result) -> false: no result here means corrupted data.
                Some(2) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
                // ListApplicationRecord(s32 entry_offset): none, count written.
                Some(3) => self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[]),
                _ => self.unimplemented_command(tls, &iface, cmd_id),
            },
            _ => self.unimplemented_command(tls, &iface, cmd_id),
        }
    }

    /// Hand out one of `ns`'s sub-interfaces (no input, one out-interface).
    fn ns_reply_with_interface(&mut self, tls: u64, handle: u64, name: &str) -> Result<()> {
        self.reply_with_interface(tls, handle, name)?;
        Ok(())
    }

    /// Answer an `…Async` command with its event, already signalled, and the finished
    /// `IAsyncValue` or `IAsyncResult` filed under `name`.
    fn ns_reply_with_async(&mut self, tls: u64, handle: u64, name: &str) -> Result<()> {
        let event = self.alloc_event("ns:async", false);
        self.signal_event(event);
        if self.ipc_is_domain_request(tls) {
            let object = self.alloc_domain_object();
            self.record_domain_object(handle, object, name);
            self.write_ipc_reply(tls, 0, &[event], &[], &[], &[object])
        } else {
            let session = self.alloc_handle();
            self.record_handle(session, name);
            self.write_ipc_reply(tls, 0, &[event], &[session], &[], &[])
        }
    }

    /// `IAsyncValue` and `IAsyncResult`, finished with success. Their ids 0 to 2 mean different
    /// things, and every answer here suits both, so an object of unknown kind is safe too.
    fn ns_async_request(&mut self, tls: u64, iface: &str, cmd_id: Option<u32>) -> Result<()> {
        let value = ns_async_value(iface);
        match cmd_id {
            // IAsyncValue::GetSize -> u64; IAsyncResult::Get, whose answer is the result.
            Some(0) => {
                let size = value.len() as u64;
                self.write_ipc_response(tls, 0, &[], &size.to_le_bytes(), &[])
            }
            // IAsyncValue::Get(out buffer); IAsyncResult::Cancel.
            Some(1) => {
                self.write_output_buffer(tls, 0, value);
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // Cancel, and both GetErrorContexts: there is no error to describe.
            Some(2) | Some(3) => {
                self.zero_output_buffer(tls, 0);
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            _ => self.unimplemented_command(tls, iface, cmd_id),
        }
    }

    /// `aoc:u` (`IAddOnContentManager`): the add-on content registered through
    /// [`Cpu::add_add_on_content`], empty by default.
    pub(crate) fn aoc_request(&mut self, tls: u64, handle: u64, cmd_id: Option<u32>) -> Result<()> {
        const CONVERT_TO_DOMAIN: u32 = 0;
        if self.ipc_is_control_request(tls) {
            return match cmd_id {
                Some(CONVERT_TO_DOMAIN) => {
                    let obj = self.alloc_domain_object();
                    self.record_domain_object(handle, obj, "aoc:u");
                    self.write_ipc_response(tls, 0, &[], &obj.to_le_bytes(), &[])
                }
                _ => self.unimplemented_command(tls, "aoc:control", cmd_id),
            };
        }
        if self.ipc_interface(tls, handle, "aoc:u") == "aoc:purchase-events" {
            return self.aoc_purchase_events_request(tls, handle, cmd_id);
        }
        match cmd_id {
            // CreateEcPurchasedEventManager / CreatePermanentEcPurchasedEventManager.
            Some(100) | Some(101) => {
                self.reply_with_interface(tls, handle, "aoc:purchase-events")?;
                Ok(())
            }
            // CountAddOnContent -> u32.
            Some(2) => {
                let count = self.add_on_content().len() as u32;
                self.write_ipc_response(tls, 0, &[], &count.to_le_bytes(), &[])
            }
            // ListAddOnContent(u32 offset, u32 count) -> u32 written, indices in
            // an out buffer.
            Some(3) => {
                let args = self.ipc_request_data(tls);
                let offset = self.mem.read_u32(args)? as usize;
                let count = self.mem.read_u32(args.wrapping_add(4))? as usize;
                let all = self.add_on_content();
                let listed = all.get(offset..).unwrap_or(&[]);
                let (addr, size) = self.ipc_output_buffer(tls, 0).unwrap_or((0, 0));
                let room = if addr == 0 { 0 } else { size as usize / 4 };
                let written = listed.len().min(count).min(room);
                for (i, index) in listed[..written].iter().enumerate() {
                    self.mem
                        .write_u32(addr.wrapping_add(u64::from(4 * i as u32)), *index)?;
                }
                self.write_ipc_response(tls, 0, &[], &(written as u32).to_le_bytes(), &[])
            }
            // GetAddOnContentBaseId -> u64.
            Some(5) => {
                let base = self.add_on_content_base_id();
                self.write_ipc_response(tls, 0, &[], &base.to_le_bytes(), &[])
            }
            // PrepareAddOnContent(s32 index): registered content is already ready.
            Some(7) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // GetAddOnContentListChangedEvent (and …WithProcessId): never signalled.
            Some(8) | Some(10) => {
                let event = match self.process().aoc_list_changed_event {
                    Some(event) => event,
                    None => {
                        let event = self.alloc_event("aoc:list-changed", true);
                        self.process_mut().aoc_list_changed_event = Some(event);
                        event
                    }
                };
                self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
            }
            // GetAddOnContentLostErrorCode: nothing can be lost mid-run.
            Some(9) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
            // NotifyMountAddOnContent / NotifyUnmountAddOnContent.
            Some(11) | Some(12) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // IsAddOnContentMountedForDebug -> bool.
            Some(13) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
            // CheckAddOnContentMountStatus: the Result is the answer; content
            // is never removed.
            Some(50) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            _ => self.unimplemented_command(tls, "aoc:u", cmd_id),
        }
    }

    /// `nn::ec::IPurchaseEventManager`: nothing is ever bought, so its event never fires.
    fn aoc_purchase_events_request(
        &mut self,
        tls: u64,
        handle: u64,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        match cmd_id {
            // SetDefaultDeliveryTarget / SetDeliveryTarget.
            Some(0) | Some(1) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // GetPurchasedEventReadableHandle.
            Some(2) => {
                let manager = self.ipc_object_key(tls, handle);
                let event = self.kept_event("aoc:purchased", manager);
                self.write_ipc_reply(tls, 0, &[event], &[], &[], &[])
            }
            _ => self.unimplemented_command(tls, "aoc:purchase-events", cmd_id),
        }
    }

    /// `caps:a` (`IAlbumAccessorService`): an album that is mounted and empty.
    /// Reporting it unmounted would be the card-removed error.
    pub(crate) fn caps_album_accessor_request(
        &mut self,
        tls: u64,
        handle: u64,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        if self.ipc_is_control_request(tls) {
            return match cmd_id {
                Some(0) => {
                    let obj = self.alloc_domain_object();
                    self.record_domain_object(handle, obj, "caps:a");
                    self.write_ipc_response(tls, 0, &[], &obj.to_le_bytes(), &[])
                }
                _ => self.write_ipc_response(tls, 0, &[], &0x1000u16.to_le_bytes(), &[]),
            };
        }
        match cmd_id {
            // GetAlbumFileCount / …Ex0 (AlbumStorage[, flags]) -> 0.
            Some(0) | Some(100) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
            // GetAlbumFileList / …Ex0 -> 0 entries written.
            Some(1) | Some(101) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
            // DeleteAlbumFile(AlbumFileId): no list names a file.
            Some(3) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // IsAlbumMounted(AlbumStorage) -> bool.
            Some(5) => self.write_ipc_response(tls, 0, &[], &[1u8], &[]),
            // GetAlbumMountResult(AlbumStorage) -> success.
            Some(16) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // GetAlbumUsage16(AlbumStorage, u64 flags): sixteen `AlbumContentsUsage`s of 0x18
            // bytes in the buffer, each counting nothing. The Data Erase applet asks.
            Some(17) => {
                self.zero_output_buffer(tls, 0);
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // Unnamed (Eden's `Unknown18`): a written length of zero. The Album
            // applet issues it first, with a 0x40-byte buffer.
            Some(18) => self.write_ipc_response(tls, 0, &[], &0u32.to_le_bytes(), &[]),
            // GetAutoSavingStorage -> bool: false, no SD card.
            Some(401) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
            // GetAlbumAccessResultForDebug -> success, in the result and the data.
            Some(50011) => self.write_ipc_response(tls, 0, &[], &0u32.to_le_bytes(), &[]),
            _ => self.unimplemented_command(tls, "caps:a", cmd_id),
        }
    }

    /// `IApplicationManagerInterface`.
    fn ns_application_manager_request(
        &mut self,
        tls: u64,
        handle: u64,
        iface: &str,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        match cmd_id {
            // ListApplicationRecord(s32 entry_offset) -> (s32 count, records).
            // The zero count must be written.
            Some(0) => self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[]),
            // GenerateApplicationRecordCount -> u64.
            Some(1) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
            // GetApplicationRecordUpdateSystemEvent: signalled, one per process.
            // The Home Menu waits on it before reading the title list.
            Some(2) => {
                let h = match self.application_record_event {
                    Some(h) => h,
                    None => {
                        let h = self.alloc_console_event("ns:record-update", false);
                        self.application_record_event = Some(h);
                        h
                    }
                };
                self.signal_event(h);
                self.write_ipc_reply(tls, 0, &[h], &[], &[], &[])
            }
            // CheckSdCardMountStatus and storage space, as `ns:content-management`.
            Some(43) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            Some(47) => {
                let (_, total) = self.storage_space(tls);
                self.write_ipc_response(tls, 0, &[], &total.to_le_bytes(), &[])
            }
            Some(48) => {
                let (free, _) = self.storage_space(tls);
                self.write_ipc_response(tls, 0, &[], &free.to_le_bytes(), &[])
            }
            // GetStorageSize(u8 storage_id) -> (s64 total, s64 free).
            Some(71) => {
                let (free, total) = self.storage_space(tls);
                let mut out = [0u8; 16];
                out[..8].copy_from_slice(&total.to_le_bytes());
                out[8..].copy_from_slice(&free.to_le_bytes());
                self.write_ipc_response(tls, 0, &[], &out, &[])
            }
            // ResumeAll: no download tasks.
            Some(70) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // GetRequestServerStopper -> IRequestServerStopper, which has no commands: holding it
            // is the request. The Data Erase applet asks.
            Some(65) => self.ns_reply_with_interface(tls, handle, "ns:request-server-stopper"),
            // The media events: never signalled, the same object every time.
            Some(cmd @ (44 | 45 | 49 | 52 | 505)) => {
                let h = match self.ns_manager_events.get(&cmd) {
                    Some(&h) => h,
                    None => {
                        let name = match cmd {
                            44 => "ns:sd-mount-status",
                            45 => "ns:gamecard-attach",
                            49 => "ns:sd-removed",
                            52 => "ns:gamecard-update",
                            _ => "ns:gamecard-mount-failure",
                        };
                        let h = self.alloc_console_event(name, false);
                        self.ns_manager_events.insert(cmd, h);
                        h
                    }
                };
                self.write_ipc_reply(tls, 0, &[h], &[], &[], &[])
            }
            // 20.0.0+, unnamed: event getters, signalled (as in Eden), one
            // object per command.
            Some(cmd @ (4022 | 4088)) => {
                let h = match self.ns_manager_events.get(&cmd) {
                    Some(&h) => h,
                    None => {
                        let name = if cmd == 4022 {
                            "ns:app-manager-4022"
                        } else {
                            "ns:app-manager-4088"
                        };
                        let h = self.alloc_event(name, false);
                        self.signal_event(h);
                        self.ns_manager_events.insert(cmd, h);
                        h
                    }
                };
                self.write_ipc_reply(tls, 0, &[h], &[], &[], &[])
            }
            // UnregisterNetworkServiceAccountWithUserSaveDataDeletion(Uid): no network account
            // is registered, so there is nothing to unregister or delete.
            Some(221) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // GetApplicationControlData(u8 source, u64 application_id) -> u32 size.
            Some(400) => self.ns_application_control_data(tls),
            // IsQualificationTransitionSupportedByProcessId(u64 process_id) -> bool.
            Some(2520) => self.write_ipc_response(tls, 0, &[], &[0u8], &[]),
            // 20.0.0+, unnamed: one u64 out, 0 (as in Eden).
            Some(4023) => self.write_ipc_response(tls, 0, &[], &0u64.to_le_bytes(), &[]),
            // 20.0.0+, unnamed: no input, no output; qlaunch panics if it fails.
            Some(4053) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // 20.0.0+, unnamed: 16 bytes in, an event and an async object out (qlaunch's client
            // stub reads that shape); which async interface it is is unknown.
            Some(4042) => self.ns_reply_with_async(tls, handle, ASYNC_UNNAMED),
            _ => self.unimplemented_command(tls, iface, cmd_id),
        }
    }

    /// `GetApplicationControlData(u8 source, u64 application_id) -> u32 size`.
    fn ns_application_control_data(&mut self, tls: u64) -> Result<()> {
        /// ncm `ContentMetaNotFound` (2005-0007).
        const CONTENT_META_NOT_FOUND: u32 = 5 | (7 << 9);
        let application_id = self
            .mem
            .read_u64(self.ipc_request_data(tls).wrapping_add(8))?;
        let Some(data) = self.application_controls.get(&application_id).cloned() else {
            self.log(
                crate::trace::Level::Warn,
                &format!(
                    "[ns] no control data for {application_id:016x}; open that title once to record it"
                ),
            );
            return self.write_ipc_response(tls, CONTENT_META_NOT_FOUND, &[], &[], &[]);
        };
        let (addr, len) = self.ipc_output_buffer(tls, 0).unwrap_or((0, 0));
        let n = data.len().min(len as usize);
        self.mem.write_bytes(addr, &data[..n])?;
        self.write_ipc_response(tls, 0, &[], &(n as u32).to_le_bytes(), &[])
    }

    /// `prepo:u` and its privileged aliases (`IPrepoService`): play reports
    /// are accepted and dropped; the queue is always empty.
    pub(crate) fn prepo_request(&mut self, tls: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_is_control_request(tls) {
            // Reports travel in map-alias buffers.
            return self.write_ipc_response(tls, 0, &[], &0u16.to_le_bytes(), &[]);
        }
        match cmd_id {
            // SaveReport / SaveReportWithUser (all four revisions) and the
            // SaveSystemReport pair.
            Some(10100..=10107) | Some(20100..=20103) => {
                self.write_ipc_response(tls, 0, &[], &[], &[])
            }
            // RequestImmediateTransmission: nothing queued.
            Some(10200) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            // GetTransmissionStatus -> s32: 0, idle.
            Some(10300) => self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[]),
            _ => self.unimplemented_command(tls, "prepo:u", cmd_id),
        }
    }

    /// `es` (`IETicketService`): no ticket is ever imported.
    pub(crate) fn es_request(&mut self, tls: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_is_control_request(tls) {
            return self.write_ipc_response(tls, 0, &[], &0u16.to_le_bytes(), &[]);
        }
        match cmd_id {
            // CountCommonTicket / CountPersonalizedTicket and the matching
            // ListCommonTicketRightsIds / ListPersonalizedTicketRightsIds
            // -> s32 count, nothing written to the buffer.
            Some(9..=12) => self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[]),
            _ => self.unimplemented_command(tls, "es", cmd_id),
        }
    }

    /// `pdm:qry` (`IQueryService`): an empty play history, as on a
    /// factory-fresh console.
    pub(crate) fn pdm_request(&mut self, tls: u64, cmd_id: Option<u32>) -> Result<()> {
        if self.ipc_is_control_request(tls) {
            return self.write_ipc_response(tls, 0, &[], &0u16.to_le_bytes(), &[]);
        }
        match cmd_id {
            // QueryAppletEvent, QueryPlayEvent, QueryAccountEvent,
            // QueryAccountPlayEvent, QueryRecentlyPlayedApplication: none.
            Some(0) | Some(5) | Some(7) | Some(8) | Some(11) => {
                self.write_ipc_response(tls, 0, &[], &0i32.to_le_bytes(), &[])
            }
            // QueryPlayStatisticsByApplicationId / ...AndUserAccountId: zeroed.
            Some(2) | Some(3) => self.write_ipc_response(tls, 0, &[], &[0u8; 0x28], &[]),
            // GetAvailablePlayEventRange / GetAvailableAccountPlayEventRange
            // -> { s32 total, s32 start, s32 end }: an empty range.
            Some(6) | Some(9) => self.write_ipc_response(tls, 0, &[], &[0u8; 12], &[]),
            _ => self.unimplemented_command(tls, "pdm:qry", cmd_id),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::cpu::Cpu;
    use crate::kernel::ipc::testing::*;

    #[test]
    fn pdm_reports_a_console_nothing_has_been_played_on() {
        let mut cpu = request(false, 5, &[]);
        cpu.pdm_request(TLS, Some(5)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0);

        let mut cpu = request(false, 2, &[0u8; 8]);
        cpu.pdm_request(TLS, Some(2)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(
            cpu.mem.read_u32(TLS + 4).unwrap() & 0x1FF,
            4 + 10 + 4,
            "0x28 bytes of statistics"
        );
        assert_eq!(cpu.read_bytes(TLS + 0x20, 0x28), vec![0u8; 0x28]);
    }

    #[test]
    fn ns_reports_the_sd_card_as_mounted() {
        let mut cpu = request(false, 43, &[]);
        cpu.register_service_handle(9, "ns:content-management");
        cpu.ns_request(TLS, 9, Some(43)).unwrap();
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "the card reads as missing"
        );

        // Free must not exceed total.
        let mut cpu = request(false, 47, &[5]);
        cpu.register_service_handle(9, "ns:content-management");
        cpu.ns_request(TLS, 9, Some(47)).unwrap();
        let total = cpu.mem.read_u64(TLS + 0x20).unwrap();
        let mut cpu = request(false, 48, &[5]);
        cpu.register_service_handle(9, "ns:content-management");
        cpu.ns_request(TLS, 9, Some(48)).unwrap();
        let free = cpu.mem.read_u64(TLS + 0x20).unwrap();
        assert!(free > 0 && free <= total, "free {free} of total {total}");
    }

    #[test]
    fn ns_space_follows_the_storage_id_and_what_the_host_reports() {
        let space = |storage: u8, cmd: u32| {
            let mut cpu = request(false, cmd, &[storage]);
            cpu.register_service_handle(9, "ns:content-management");
            cpu.set_storage_usage(crate::cpu::StorageUsage {
                sd: 100,
                system: 300,
                user: 20,
                free: 1000,
            });
            cpu.ns_request(TLS, 9, Some(cmd)).unwrap();
            cpu.mem.read_u64(TLS + 0x20).unwrap()
        };
        assert_eq!(space(5, 47), 1100, "SD total");
        assert_eq!(space(3, 47), 1300, "system total");
        assert_eq!(space(4, 47), 1020, "user total");
        assert_eq!(space(4, 48), 1000, "user free");
        assert_eq!(space(2, 47), 0, "no game card");
    }

    #[test]
    fn the_web_applets_document_and_record_queries_are_answered() {
        for (iface, command) in [
            ("ns:document", 92u32),
            ("ns:document", 23),
            ("ns:read-only-record", 2),
        ] {
            let mut cpu = request(false, command, &[]);
            cpu.register_service_handle(9, iface);
            cpu.ns_request(TLS, 9, Some(command)).unwrap();
            assert_eq!(
                cpu.mem.read_u32(TLS + 0x18).unwrap(),
                0,
                "{iface} {command}"
            );
        }
        let mut cpu = request(false, 92, &[]);
        cpu.register_service_handle(9, "ns:document");
        cpu.ns_request(TLS, 9, Some(92)).unwrap();
        let id = cpu.process().program_id;
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), id);
    }

    #[test]
    fn ns_hands_out_the_interface_each_getter_names() {
        for (command, expected) in [
            (7988u32, "ns:dynamic-rights"),
            (7989, "ns:read-only-control"),
            (7991, "ns:read-only-record"),
            (7992, "ns:ecommerce"),
            (7993, "ns:app-version"),
            (7994, "ns:factory-reset"),
            (7995, "ns:account-proxy"),
            (7996, "ns:app-manager"),
            (7997, "ns:download-task"),
            (7998, "ns:content-management"),
            (7999, "ns:document"),
        ] {
            let mut cpu = request(false, command, &[]);
            cpu.register_service_handle(9, "ns:am2");
            cpu.ns_request(TLS, 9, Some(command)).unwrap();
            assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "{command}");
            let session = cpu.mem.read_u32(TLS + 0x0C).unwrap() as u64;
            assert_ne!(session, 0, "{command}");
            assert_eq!(cpu.service_name(session), Some(expected), "{command}");
        }
    }

    #[test]
    fn ns_reports_a_console_with_nothing_installed() {
        // The count is written even when zero.
        let mut cpu = request(false, 7996, &[]);
        cpu.register_service_handle(9, "ns:am2");
        cpu.ns_request(TLS, 9, Some(7996)).unwrap();
        let manager = cpu.mem.read_u32(TLS + 0x0C).unwrap() as u64;

        write_request(&mut cpu, 0, &0i32.to_le_bytes()); // ListApplicationRecord
        cpu.ns_request(TLS, manager, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "record count");

        // Not even the running title has a record.
        let mut cpu = request(false, 7991, &[]);
        cpu.register_service_handle(9, "ns:am2");
        cpu.ns_request(TLS, 9, Some(7991)).unwrap();
        let records = cpu.mem.read_u32(TLS + 0x0C).unwrap() as u64;

        write_request(
            &mut cpu,
            0,
            &crate::kernel::ipc::DEFAULT_PROGRAM_ID.to_le_bytes(),
        );
        cpu.ns_request(TLS, records, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(
            cpu.mem.read_u32(TLS + 4).unwrap() & 0x1FF,
            4 + 1 + 4,
            "one data word"
        );
        assert_eq!(cpu.mem.read_u8(TLS + 0x20).unwrap(), 0, "has record");

        write_request(&mut cpu, 3, &0i32.to_le_bytes());
        cpu.ns_request(TLS, records, Some(3)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(
            cpu.mem.read_u32(TLS + 4).unwrap() & 0x1FF,
            4 + 1 + 4,
            "one data word"
        );
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "record count");
    }

    #[test]
    fn control_data_is_served_for_a_recorded_title_only() {
        const RECORDED: u64 = 0x0100_7EF0_0011_E000;
        let mut payload = [0u8; 0x10];
        payload[8..].copy_from_slice(&RECORDED.to_le_bytes());
        let mut cpu = request(false, 400, &[]);
        cpu.mem.map_zero(0x10000, 0x30000).unwrap();
        cpu.register_service_handle(9, "ns:app-manager");
        cpu.add_application_control(RECORDED, b"Name", &[0xFF, 0xD8, 0xFF, 0xE0]);

        write_map_buffer_request(&mut cpu, 400, &payload, 0x10000, 0x24000, false);
        cpu.ns_request(TLS, 9, Some(400)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(
            cpu.mem.read_u32(TLS + 0x20).unwrap(),
            0x4004,
            "NACP plus icon"
        );
        assert_eq!(
            cpu.mem.read_u32(0x10000).unwrap(),
            u32::from_le_bytes(*b"Name")
        );
        assert_eq!(
            cpu.mem.read_u32(0x14000).unwrap(),
            0xE0FF_D8FF,
            "icon after the NACP"
        );

        payload[8..].copy_from_slice(&(RECORDED + 0x1000).to_le_bytes());
        write_map_buffer_request(&mut cpu, 400, &payload, 0x10000, 0x24000, false);
        cpu.ns_request(TLS, 9, Some(400)).unwrap();
        assert_ne!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "an unrecorded title fails"
        );
    }

    #[test]
    fn ns_reports_a_command_it_does_not_implement_rather_than_succeeding() {
        // Unimplemented commands must fail, not be faked.
        let mut cpu = request(false, 400, &[]);
        cpu.register_service_handle(9, "ns:am2");
        cpu.ns_request(TLS, 9, Some(400)).unwrap();
        const UNKNOWN_COMMAND_ID: u32 = 10 | (221 << 9);
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), UNKNOWN_COMMAND_ID);
    }

    #[test]
    fn the_system_update_control_reports_no_update() {
        let mut cpu = request(false, 1, &[]);
        cpu.register_service_handle(9, "ns:su");
        cpu.ns_request(TLS, 9, Some(1)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        let control = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        assert_eq!(cpu.service_name(control), Some("ns:system-update-control"));

        let mut cpu = request(false, 0, &[]);
        cpu.register_service_handle(9, "ns:system-update-control");
        cpu.ns_request(TLS, 9, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(
            cpu.mem.read_u8(TLS + 0x20).unwrap(),
            0,
            "nothing downloaded"
        );
    }

    /// The copy-handle event and moved session of an `…Async` reply, after checking it succeeded.
    fn async_reply(cpu: &Cpu) -> (u64, u64) {
        // Header, handle descriptor, one copy and one move handle; the data area is at 0x20.
        assert_eq!(cpu.mem.read_u32(TLS + 8).unwrap(), (1 << 1) | (1 << 5));
        assert_eq!(cpu.mem.read_u32(TLS + 0x28).unwrap(), 0, "result");
        let event = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        let session = u64::from(cpu.mem.read_u32(TLS + 0x10).unwrap());
        (event, session)
    }

    #[test]
    fn the_latest_update_check_finishes_at_once_and_finds_the_console_up_to_date() {
        const BUFFER: u64 = 0x4000;
        let mut cpu = request(false, 1, &[]);
        cpu.register_service_handle(9, "ns:system-update-control");
        cpu.ns_request(TLS, 9, Some(1)).unwrap();
        let (event, session) = async_reply(&cpu);
        assert!(cpu.events[&event].signaled, "the check is already done");
        assert_eq!(cpu.service_name(session), Some("ns:async-latest-update"));

        // GetSize: one byte, a LatestSystemUpdate.
        write_request(&mut cpu, 0, &[]);
        cpu.ns_request(TLS, session, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), 1);

        // Get: UpToDate, written over whatever the buffer held.
        cpu.mem.map_zero(BUFFER, 0x10).unwrap();
        cpu.mem.write_u8(BUFFER, 0xff).unwrap();
        write_map_buffer_request(&mut cpu, 1, &[], BUFFER, 0x10, false);
        cpu.ns_request(TLS, session, Some(1)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(cpu.mem.read_u8(BUFFER).unwrap(), 0, "UpToDate");
    }

    #[test]
    fn the_unnamed_async_command_finishes_with_success_and_nothing_to_read() {
        let mut cpu = request(false, 4042, &[0u8; 0x10]);
        cpu.register_service_handle(9, "ns:app-manager");
        cpu.ns_request(TLS, 9, Some(4042)).unwrap();
        let (event, session) = async_reply(&cpu);
        assert!(cpu.events[&event].signaled);
        assert_eq!(cpu.service_name(session), Some("ns:async-unnamed"));

        // As IAsyncResult::Get, success; as IAsyncValue::GetSize, nothing to read.
        for cmd in 0..=3 {
            write_request(&mut cpu, cmd, &[]);
            cpu.ns_request(TLS, session, Some(cmd)).unwrap();
            assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "cmd {cmd}");
        }
        write_request(&mut cpu, 0, &[]);
        cpu.ns_request(TLS, session, Some(0)).unwrap();
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), 0);
    }

    #[test]
    fn the_unnamed_ecommerce_commands_reply_with_a_finished_async_object() {
        for cmd in [8, 10] {
            let mut cpu = request(false, cmd, &[0u8; 0x18]);
            cpu.register_service_handle(9, "ns:ecommerce");
            cpu.ns_request(TLS, 9, Some(cmd)).unwrap();
            let (event, session) = async_reply(&cpu);
            assert!(cpu.events[&event].signaled, "cmd {cmd}");
            assert_eq!(cpu.service_name(session), Some("ns:async-unnamed"));
        }
    }

    #[test]
    fn unregistering_a_network_service_account_succeeds() {
        let mut cpu = request(false, 221, &[0u8; 0x10]);
        cpu.register_service_handle(9, "ns:app-manager");
        cpu.ns_request(TLS, 9, Some(221)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
    }

    #[test]
    fn the_request_server_stopper_is_an_object_with_no_commands() {
        let mut cpu = request(false, 65, &[]);
        cpu.register_service_handle(9, "ns:app-manager");
        cpu.ns_request(TLS, 9, Some(65)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        let stopper = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        assert_eq!(cpu.service_name(stopper), Some("ns:request-server-stopper"));

        write_request(&mut cpu, 0, &[]);
        cpu.ns_request(TLS, stopper, Some(0)).unwrap();
        assert_ne!(
            cpu.mem.read_u32(TLS + 0x18).unwrap(),
            0,
            "it has nothing to answer"
        );
    }

    #[test]
    fn the_album_usage_counts_nothing_in_any_of_its_sixteen_entries() {
        const BUFFER: u64 = 0x4000;
        const USAGE16: u32 = 16 * 0x18;
        let mut cpu = request_with_recv_buffer(17, &[0u8; 0x10], BUFFER, USAGE16);
        cpu.mem.map_zero(BUFFER, 0x1000).unwrap();
        for at in 0..USAGE16 {
            cpu.mem.write_u8(BUFFER + u64::from(at), 0xaa).unwrap();
        }
        cpu.register_service_handle(9, "caps:a");
        cpu.caps_album_accessor_request(TLS, 9, Some(17)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "result");
        assert_eq!(cpu.read_bytes(BUFFER, USAGE16), vec![0u8; USAGE16 as usize]);
    }

    /// Drive one `aoc:u` command on a session opened under that service.
    fn aoc(cpu: &mut Cpu, command_id: u32) {
        cpu.register_service_handle(9, "aoc:u");
        cpu.aoc_request(TLS, 9, Some(command_id)).unwrap();
    }

    #[test]
    fn aoc_reports_a_title_nobody_has_bought_add_on_content_for() {
        const SFCO: u32 = 0x4F43_4653;
        const PROGRAM_ID: u64 = 0x0100_4890_117B_2000;

        let mut cpu = request(false, 2, &[]);
        aoc(&mut cpu, 2);
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "Result");
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "count");

        // GetAddOnContentBaseId -> program id + 0x1000.
        let mut cpu = request(false, 5, &[]);
        cpu.set_program_id(PROGRAM_ID);
        aoc(&mut cpu, 5);
        assert_eq!(cpu.mem.read_u64(TLS + 0x20).unwrap(), PROGRAM_ID + 0x1000);

        let mut cpu = request(false, 50, &[]);
        aoc(&mut cpu, 50);
        assert_eq!(cpu.mem.read_u32(TLS + 0x10).unwrap(), SFCO);
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "Result");
    }

    #[test]
    fn the_purchase_event_manager_hands_out_an_event_that_never_fires() {
        let mut cpu = request(false, 100, &[]);
        aoc(&mut cpu, 100);
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "Result");
        let manager = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        assert_eq!(cpu.service_name(manager), Some("aoc:purchase-events"));

        marshal(&mut cpu, false, 2, &[]);
        cpu.aoc_request(TLS, manager, Some(2)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x1c).unwrap(), 0, "Result");
        let event = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        assert!(cpu.events.contains_key(&event), "a copied event handle");
        assert!(!cpu.events[&event].signaled);
    }

    #[test]
    fn registered_add_on_content_is_counted_listed_and_mountable() {
        const PROGRAM_ID: u64 = 0x0100_BEE0_17FC_0000;
        const BUFFER: u64 = 0x4000;
        // Two DLC containers with a gap between their indices.
        let content = [PROGRAM_ID + 0x1001, PROGRAM_ID + 0x1004];

        let register = |cpu: &mut Cpu| {
            cpu.set_program_id(PROGRAM_ID);
            for id in content {
                let src = switch_formats::source::MemSource(vec![0u8; 0x20]);
                assert_eq!(
                    cpu.add_add_on_content(id, Box::new(src)),
                    Some((id - PROGRAM_ID - 0x1000) as u32)
                );
            }
        };

        let mut cpu = request(false, 2, &[]);
        register(&mut cpu);
        aoc(&mut cpu, 2);
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "Result");
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 2, "count");

        let mut list_args = [0u8; 8];
        list_args[4..].copy_from_slice(&8u32.to_le_bytes()); // offset 0, room for 8
        let mut cpu = request_with_recv_buffer(3, &list_args, BUFFER, 0x20);
        cpu.mem.map_zero(BUFFER, 0x100).unwrap();
        register(&mut cpu);
        cpu.register_service_handle(9, "aoc:u");
        cpu.aoc_request(TLS, 9, Some(3)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 2, "written");
        assert_eq!(cpu.mem.read_u32(BUFFER).unwrap(), 1);
        assert_eq!(cpu.mem.read_u32(BUFFER + 4).unwrap(), 4);

        // An offset past the end is the end of the list, not an error.
        let mut args = [0u8; 8];
        args[..4].copy_from_slice(&2u32.to_le_bytes());
        args[4..].copy_from_slice(&8u32.to_le_bytes());
        let mut cpu = request_with_recv_buffer(3, &args, BUFFER, 0x20);
        cpu.mem.map_zero(BUFFER, 0x100).unwrap();
        register(&mut cpu);
        cpu.register_service_handle(9, "aoc:u");
        cpu.aoc_request(TLS, 9, Some(3)).unwrap();
        assert_eq!(cpu.mem.read_u32(TLS + 0x18).unwrap(), 0, "Result");
        assert_eq!(cpu.mem.read_u32(TLS + 0x20).unwrap(), 0, "written");

        // `fsp-srv`'s OpenDataStorageByDataId mounts them by base id + index.
        let mut cpu = Cpu::new();
        register(&mut cpu);
        assert!(cpu.has_data_archive(content[0]));
    }

    #[test]
    fn add_on_content_belonging_to_another_title_is_refused() {
        // A DLC's id is its base title's plus an index below 0x800.
        let mut cpu = Cpu::new();
        cpu.set_program_id(0x0100_BEE0_17FC_0000);
        let src = || Box::new(switch_formats::source::MemSource(vec![0u8; 0x10]));
        assert_eq!(cpu.add_add_on_content(0x0100_0000_0000_1001, src()), None);
        assert_eq!(cpu.add_add_on_content(0x0100_BEE0_17FC_1801, src()), None);
        assert!(cpu.add_on_content().is_empty());
    }

    #[test]
    fn the_add_on_content_list_never_changes_so_its_event_never_fires() {
        // The ...WithProcessId form must hand out the same event.
        let mut cpu = request(false, 8, &[]);
        aoc(&mut cpu, 8);
        let event = u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap());
        assert_ne!(
            event, 0,
            "GetAddOnContentListChangedEvent handed back no handle"
        );
        assert_eq!(cpu.event_name(event), Some("aoc:list-changed"));
        assert_eq!(cpu.event_signaled(event), Some(false));

        marshal(&mut cpu, false, 10, &[]);
        cpu.aoc_request(TLS, 9, Some(10)).unwrap();
        assert_eq!(u64::from(cpu.mem.read_u32(TLS + 0x0c).unwrap()), event);
    }
}
