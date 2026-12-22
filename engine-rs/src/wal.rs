use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::types::{
    AccountId, CancelRequest, OrderRequest, OrderType, Qty, Side, StpPolicy, TimeInForce,
};

const WAL_MAGIC: &[u8; 8] = b"QEWAL001";
const WAL_VERSION: u32 = 1;

const TAG_CREATE_ACCOUNT: u8 = 1;
const TAG_SUBMIT_ORDER: u8 = 2;
const TAG_CANCEL_ORDER: u8 = 3;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum WalCommand {
    CreateAccount {
        account_id: AccountId,
        initial_cash: i128,
        initial_shares: Qty,
    },
    SubmitOrder(OrderRequest),
    CancelOrder(CancelRequest),
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated WAL payload",
            ));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_i128(&mut self) -> io::Result<i128> {
        Ok(i128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }

    fn finish(self) -> io::Result<()> {
        if self.pos != self.buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "trailing bytes in WAL payload",
            ));
        }
        Ok(())
    }
}

impl WalCommand {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        match *self {
            WalCommand::CreateAccount {
                account_id,
                initial_cash,
                initial_shares,
            } => {
                out.push(TAG_CREATE_ACCOUNT);
                out.extend_from_slice(&account_id.to_le_bytes());
                out.extend_from_slice(&initial_cash.to_le_bytes());
                out.extend_from_slice(&initial_shares.to_le_bytes());
            }
            WalCommand::SubmitOrder(req) => {
                out.push(TAG_SUBMIT_ORDER);
                out.extend_from_slice(&req.order_id.to_le_bytes());
                out.extend_from_slice(&req.account_id.to_le_bytes());
                out.push(req.side as u8);
                out.push(req.order_type as u8);
                out.push(req.tif as u8);
                out.extend_from_slice(&req.price.to_le_bytes());
                out.extend_from_slice(&req.qty.to_le_bytes());
                out.push(req.stp as u8);
                out.extend_from_slice(&req.timestamp_ns.to_le_bytes());
            }
            WalCommand::CancelOrder(req) => {
                out.push(TAG_CANCEL_ORDER);
                out.extend_from_slice(&req.order_id.to_le_bytes());
                out.extend_from_slice(&req.account_id.to_le_bytes());
                out.extend_from_slice(&req.timestamp_ns.to_le_bytes());
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        let mut r = Reader::new(bytes);
        let tag = r.read_u8()?;
        let cmd = match tag {
            TAG_CREATE_ACCOUNT => {
                let account_id = r.read_u32()?;
                let initial_cash = r.read_i128()?;
                let initial_shares = r.read_i64()?;
                WalCommand::CreateAccount {
                    account_id,
                    initial_cash,
                    initial_shares,
                }
            }
            TAG_SUBMIT_ORDER => {
                let order_id = r.read_u64()?;
                let account_id = r.read_u32()?;
                let side = Side::from_u8(r.read_u8()?).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid side byte")
                })?;
                let order_type = OrderType::from_u8(r.read_u8()?).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid order_type byte")
                })?;
                let tif = TimeInForce::from_u8(r.read_u8()?).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid tif byte")
                })?;
                let price = r.read_i64()?;
                let qty = r.read_i64()?;
                let stp = StpPolicy::from_u8(r.read_u8()?).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid stp byte")
                })?;
                let timestamp_ns = r.read_u64()?;
                WalCommand::SubmitOrder(OrderRequest {
                    order_id,
                    account_id,
                    side,
                    order_type,
                    tif,
                    price,
                    qty,
                    stp,
                    timestamp_ns,
                })
            }
            TAG_CANCEL_ORDER => {
                let order_id = r.read_u64()?;
                let account_id = r.read_u32()?;
                let timestamp_ns = r.read_u64()?;
                WalCommand::CancelOrder(CancelRequest {
                    order_id,
                    account_id,
                    timestamp_ns,
                })
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown WAL tag: {tag}"),
                ));
            }
        };
        r.finish()?;
        Ok(cmd)
    }
}

pub struct WalWriter {
    writer: BufWriter<File>,
}

impl WalWriter {
    pub fn create<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(WAL_MAGIC)?;
        writer.write_all(&WAL_VERSION.to_le_bytes())?;
        Ok(Self { writer })
    }

    pub fn append(&mut self, cmd: &WalCommand) -> io::Result<()> {
        let payload = cmd.encode();
        let len = payload.len() as u32;
        let checksum = crc32(&payload);
        self.writer.write_all(&len.to_le_bytes())?;
        self.writer.write_all(&payload)?;
        self.writer.write_all(&checksum.to_le_bytes())?;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }

    pub fn sync_data(&mut self) -> io::Result<()> {
        self.writer.flush()?;
        self.writer.get_ref().sync_data()
    }
}

pub fn read_wal<P: AsRef<Path>>(path: P) -> io::Result<Vec<WalCommand>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != WAL_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid WAL magic header",
        ));
    }

    let mut ver_bytes = [0u8; 4];
    reader.read_exact(&mut ver_bytes)?;
    let version = u32::from_le_bytes(ver_bytes);
    if version != WAL_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported WAL version: {version}"),
        ));
    }

    let mut commands = Vec::new();
    let mut len_bytes = [0u8; 4];

    loop {
        match reader.read_exact(&mut len_bytes) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let len = u32::from_le_bytes(len_bytes) as usize;
        if len == 0 || len > 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid WAL frame length: {len}"),
            ));
        }

        let mut payload = vec![0u8; len];
        reader.read_exact(&mut payload)?;

        let mut crc_bytes = [0u8; 4];
        reader.read_exact(&mut crc_bytes)?;
        let stored_crc = u32::from_le_bytes(crc_bytes);
        let computed_crc = crc32(&payload);
        if stored_crc != computed_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("WAL CRC mismatch: stored={stored_crc:#x}, computed={computed_crc:#x}"),
            ));
        }

        commands.push(WalCommand::decode(&payload)?);
    }

    Ok(commands)
}