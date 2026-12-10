"""toyfs.py - a toy file system on a simulated disk.

The whole file system (superblock, bitmaps, inode table, directories, file
data) lives inside ONE bytearray. Nothing here prints or calls input(): methods
return values or raise FSError, so a shell (fsshell.py, later PyShell) can
drive it.

Layout (256-byte blocks, 256 blocks = 64 KB):
    block 0        superblock
    block 1        inode bitmap  (64 bits)
    block 2        data bitmap   (256 bits, one per block)
    blocks 3-18    inode table   (64 inodes x 64 bytes, 4 per block)
    blocks 19-255  data blocks   (237)
"""
import functools
import os
import struct
import threading

# ---- parameters (everything below is derived from these) -------------------
BLOCK_SIZE = 256
NUM_BLOCKS = 256
NUM_INODES = 64
INODE_SIZE = 64
DIRENT_SIZE = 32
NAME_MAX = 28
N_DIRECT = 10

PTRS_PER_BLOCK = BLOCK_SIZE // 4                      # 64
INODES_PER_BLOCK = BLOCK_SIZE // INODE_SIZE           # 4
ENTRIES_PER_BLOCK = BLOCK_SIZE // DIRENT_SIZE         # 8
INODE_TABLE_BLOCKS = NUM_INODES // INODES_PER_BLOCK   # 16

SUPER_BLOCK = 0
INODE_BITMAP_BLOCK = 1
DATA_BITMAP_BLOCK = 2
INODE_TABLE_START = 3
DATA_START = INODE_TABLE_START + INODE_TABLE_BLOCKS   # 19
NUM_DATA_BLOCKS = NUM_BLOCKS - DATA_START             # 237

MAX_FILE_BLOCKS = N_DIRECT + PTRS_PER_BLOCK           # 74
MAX_FILE_SIZE = MAX_FILE_BLOCKS * BLOCK_SIZE          # 18,944
IMAGE_SIZE = NUM_BLOCKS * BLOCK_SIZE

FREE, FILE, DIR = 0, 1, 2
ROOT = 0

MAGIC = 0x544F5946  # "TOYF"
_SUPER = (MAGIC, BLOCK_SIZE, NUM_BLOCKS, NUM_INODES,
          INODE_BITMAP_BLOCK, DATA_BITMAP_BLOCK, INODE_TABLE_START, DATA_START)
_SUPER_FMT = "<8I"
_INODE_FMT = "<BI10II"          # type, size, direct[10], indirect = 49 bytes


class FSError(Exception):
    """Raised for every file system error (message is the error text)."""


class Inode:
    """A parsed inode (only a temporary view; the truth is in the bytearray)."""
    __slots__ = ("type", "size", "direct", "indirect")

    def __init__(self, type=FREE, size=0, direct=None, indirect=0):
        self.type = type
        self.size = size
        self.direct = list(direct) if direct else [0] * N_DIRECT
        self.indirect = indirect


def _locked(method):
    """Every public method takes the one file system lock."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


def _ceil_div(a, b):
    return -(-a // b)


class ToyFS:
    def __init__(self, image_path=None):
        # RLock so a public method can never deadlock on itself.
        self._lock = threading.RLock()
        self.image_path = image_path
        self.disk = bytearray(IMAGE_SIZE)
        if image_path and os.path.exists(image_path):
            self.load(image_path)
        else:
            self.mkfs()

    # ======================================================================
    # Low-level helpers (no locking: only public methods lock)
    # ======================================================================
    def _bit_get(self, bitmap_block, i):
        return (self.disk[bitmap_block * BLOCK_SIZE + i // 8] >> (i % 8)) & 1

    def _bit_set(self, bitmap_block, i, value):
        pos = bitmap_block * BLOCK_SIZE + i // 8
        if value:
            self.disk[pos] |= 1 << (i % 8)
        else:
            self.disk[pos] &= ~(1 << (i % 8)) & 0xFF

    def _write_block(self, b, data):
        start = b * BLOCK_SIZE
        self.disk[start:start + BLOCK_SIZE] = bytes(data).ljust(BLOCK_SIZE, b"\0")

    def _inode_offset(self, n):
        return (INODE_TABLE_START + n // INODES_PER_BLOCK) * BLOCK_SIZE \
            + (n % INODES_PER_BLOCK) * INODE_SIZE

    def _get_inode(self, n):
        v = struct.unpack_from(_INODE_FMT, self.disk, self._inode_offset(n))
        return Inode(v[0], v[1], v[2:12], v[12])

    def _put_inode(self, n, ino):
        struct.pack_into(_INODE_FMT, self.disk, self._inode_offset(n),
                         ino.type, ino.size, *ino.direct, ino.indirect)

    # ---- allocation ------------------------------------------------------
    def _alloc_inode(self):
        for n in range(NUM_INODES):
            if not self._bit_get(INODE_BITMAP_BLOCK, n):
                self._bit_set(INODE_BITMAP_BLOCK, n, 1)
                return n
        raise FSError("no free inodes")

    def _alloc_block(self):
        for b in range(DATA_START, NUM_BLOCKS):          # first-fit
            if not self._bit_get(DATA_BITMAP_BLOCK, b):
                self._bit_set(DATA_BITMAP_BLOCK, b, 1)
                self._write_block(b, b"")                # zero it
                return b
        raise FSError("disk full")

    def _free_block(self, b):
        self._bit_set(DATA_BITMAP_BLOCK, b, 0)

    def _free_inode(self, n):
        self._bit_set(INODE_BITMAP_BLOCK, n, 0)
        self._put_inode(n, Inode())

    def _free_inode_count(self):
        return sum(1 for n in range(NUM_INODES)
                   if not self._bit_get(INODE_BITMAP_BLOCK, n))

    def _free_block_count(self):
        return sum(1 for b in range(DATA_START, NUM_BLOCKS)
                   if not self._bit_get(DATA_BITMAP_BLOCK, b))

    # ---- block lists -----------------------------------------------------
    def _blocks_of(self, ino):
        """Data blocks in order (direct first, then the indirect list)."""
        blocks = [b for b in ino.direct if b]
        if ino.indirect:
            base = ino.indirect * BLOCK_SIZE
            for i in range(PTRS_PER_BLOCK):
                b = struct.unpack_from("<I", self.disk, base + 4 * i)[0]
                if b:
                    blocks.append(b)
        return blocks

    def _free_all_blocks(self, ino):
        for b in self._blocks_of(ino):
            self._free_block(b)
        if ino.indirect:
            self._free_block(ino.indirect)
        ino.direct = [0] * N_DIRECT
        ino.indirect = 0

    # ---- directories -----------------------------------------------------
    def _dir_slots(self, ino):
        for b in ino.direct:
            if b:
                for k in range(ENTRIES_PER_BLOCK):
                    yield b * BLOCK_SIZE + k * DIRENT_SIZE

    def _slot_name(self, off):
        return bytes(self.disk[off:off + NAME_MAX]).rstrip(b"\0")

    def _slot_inum(self, off):
        return struct.unpack_from("<I", self.disk, off + NAME_MAX)[0]

    def _dir_lookup(self, ino, name):
        for off in self._dir_slots(ino):
            if self._slot_name(off) == name:
                return self._slot_inum(off)
        return None

    def _dir_is_empty(self, ino):
        return all(not self._slot_name(off) for off in self._dir_slots(ino))

    def _dir_extra_blocks(self, ino):
        """Blocks needed to add one entry: 0 if a slot is free, else 1."""
        for off in self._dir_slots(ino):
            if not self._slot_name(off):
                return 0
        if 0 not in ino.direct:
            raise FSError("directory full")
        return 1

    def _dir_add(self, dir_inum, dir_ino, name, inum):
        off = None
        for o in self._dir_slots(dir_ino):
            if not self._slot_name(o):
                off = o
                break
        if off is None:                                   # grow the directory
            if 0 not in dir_ino.direct:
                raise FSError("directory full")
            b = self._alloc_block()
            dir_ino.direct[dir_ino.direct.index(0)] = b
            self._put_inode(dir_inum, dir_ino)
            off = b * BLOCK_SIZE
        self.disk[off:off + DIRENT_SIZE] = \
            name.ljust(NAME_MAX, b"\0") + struct.pack("<I", inum)

    def _dir_remove(self, ino, name):
        for off in self._dir_slots(ino):
            if self._slot_name(off) == name:
                self.disk[off:off + DIRENT_SIZE] = bytes(DIRENT_SIZE)
                return

    # ---- paths -----------------------------------------------------------
    def _split(self, path):
        """'/a//b/' -> [b'a', b'b'].  Empty parts are ignored."""
        if not isinstance(path, str) or not path.startswith("/"):
            raise FSError("invalid path")
        parts = []
        for p in path.split("/"):
            if not p:
                continue
            name = p.encode("utf-8")
            if name in (b".", b"..") or b"\0" in name:
                raise FSError("invalid path")
            if len(name) > NAME_MAX:
                raise FSError("name too long")
            parts.append(name)
        return parts

    def _resolve(self, parts):
        cur = ROOT
        for name in parts:
            ino = self._get_inode(cur)
            if ino.type != DIR:
                raise FSError("not a directory")
            nxt = self._dir_lookup(ino, name)
            if nxt is None:
                raise FSError("not found")
            cur = nxt
        return cur

    def _resolve_parent(self, parts):
        """Returns (parent inode number, parent Inode, final name)."""
        pinum = self._resolve(parts[:-1])
        pino = self._get_inode(pinum)
        if pino.type != DIR:
            raise FSError("not a directory")
        return pinum, pino, parts[-1]

    # ======================================================================
    # Public API
    # ======================================================================
    @_locked
    def mkfs(self):
        """Format: zero the disk, superblock, reserve metadata, make root."""
        self.disk = bytearray(IMAGE_SIZE)
        struct.pack_into(_SUPER_FMT, self.disk, 0, *_SUPER)
        for b in range(DATA_START):
            self._bit_set(DATA_BITMAP_BLOCK, b, 1)
        self._bit_set(INODE_BITMAP_BLOCK, ROOT, 1)
        b = self._alloc_block()
        d = [b] + [0] * (N_DIRECT - 1)
        self._put_inode(ROOT, Inode(DIR, 0, d, 0))

    @_locked
    def mkdir(self, path):
        parts = self._split(path)
        if not parts:
            raise FSError("exists")
        pinum, pino, name = self._resolve_parent(parts)
        if self._dir_lookup(pino, name) is not None:
            raise FSError("exists")
        need = 1 + self._dir_extra_blocks(pino)
        if self._free_inode_count() < 1:
            raise FSError("no free inodes")
        if self._free_block_count() < need:
            raise FSError("disk full")
        inum = self._alloc_inode()
        b = self._alloc_block()
        self._put_inode(inum, Inode(DIR, 0, [b] + [0] * (N_DIRECT - 1), 0))
        self._dir_add(pinum, pino, name, inum)

    @_locked
    def write(self, path, data):
        """Create the file or replace its contents. data is bytes (or str)."""
        if isinstance(data, str):
            data = data.encode("utf-8")
        data = bytes(data)
        parts = self._split(path)
        if not parts:
            raise FSError("is a directory")
        pinum, pino, name = self._resolve_parent(parts)
        existing = self._dir_lookup(pino, name)
        eino = None
        if existing is not None:
            eino = self._get_inode(existing)
            if eino.type == DIR:
                raise FSError("is a directory")
        if len(data) > MAX_FILE_SIZE:
            raise FSError("file too large")

        # ---- validate everything before touching the disk ----
        nd = _ceil_div(len(data), BLOCK_SIZE)
        need = nd + (1 if nd > N_DIRECT else 0)
        reusable = 0
        extra = 0
        if eino is not None:
            reusable = len(self._blocks_of(eino)) + (1 if eino.indirect else 0)
        else:
            if self._free_inode_count() < 1:
                raise FSError("no free inodes")
            extra = self._dir_extra_blocks(pino)
        if self._free_block_count() + reusable < need + extra:
            raise FSError("disk full")

        # ---- modify ----
        if eino is not None:
            inum = existing
            self._free_all_blocks(eino)
        else:
            inum = self._alloc_inode()
            eino = Inode(FILE)
        blocks = []
        for i in range(nd):
            b = self._alloc_block()
            self._write_block(b, data[i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE])
            blocks.append(b)
        eino.type = FILE
        eino.size = len(data)
        eino.direct = blocks[:N_DIRECT] + [0] * (N_DIRECT - len(blocks[:N_DIRECT]))
        if nd > N_DIRECT:
            pb = self._alloc_block()
            rest = blocks[N_DIRECT:]
            self._write_block(pb, struct.pack("<%dI" % len(rest), *rest))
            eino.indirect = pb
        else:
            eino.indirect = 0
        self._put_inode(inum, eino)
        if existing is None:
            self._dir_add(pinum, pino, name, inum)

    @_locked
    def read(self, path):
        inum = self._resolve(self._split(path))
        ino = self._get_inode(inum)
        if ino.type != FILE:
            raise FSError("is a directory")
        raw = b"".join(bytes(self.disk[b * BLOCK_SIZE:(b + 1) * BLOCK_SIZE])
                       for b in self._blocks_of(ino))
        return raw[:ino.size]                              # trim padding

    @_locked
    def rm(self, path):
        parts = self._split(path)
        if not parts:
            raise FSError("cannot remove root")
        pinum, pino, name = self._resolve_parent(parts)
        inum = self._dir_lookup(pino, name)
        if inum is None:
            raise FSError("not found")
        ino = self._get_inode(inum)
        if ino.type == DIR and not self._dir_is_empty(ino):
            raise FSError("directory not empty")
        self._free_all_blocks(ino)
        self._free_inode(inum)
        self._dir_remove(pino, name)

    @_locked
    def ls(self, path):
        """List of (name, size). Directories end with '/' and show size 0."""
        parts = self._split(path)
        inum = self._resolve(parts)
        ino = self._get_inode(inum)
        if ino.type == FILE:
            return [(parts[-1].decode("utf-8", "replace"), ino.size)]
        out = []
        for off in self._dir_slots(ino):
            name = self._slot_name(off)
            if not name:
                continue
            child = self._get_inode(self._slot_inum(off))
            text = name.decode("utf-8", "replace")
            out.append((text + "/", 0) if child.type == DIR else (text, child.size))
        return out

    @_locked
    def stat(self, path):
        inum = self._resolve(self._split(path))
        ino = self._get_inode(inum)
        return {"inode": inum,
                "type": "dir" if ino.type == DIR else "file",
                "size": ino.size,
                "blocks": self._blocks_of(ino),
                "pointer_block": ino.indirect or None}

    @_locked
    def fsstat(self):
        files = dirs = 0
        for n in range(NUM_INODES):
            if self._bit_get(INODE_BITMAP_BLOCK, n):
                if self._get_inode(n).type == DIR:
                    dirs += 1
                else:
                    files += 1
        inodes_free = self._free_inode_count()
        blocks_free = self._free_block_count()
        return {"inodes_used": NUM_INODES - inodes_free,
                "inodes_total": NUM_INODES,
                "inodes_free": inodes_free,
                "blocks_used": NUM_DATA_BLOCKS - blocks_free,
                "blocks_total": NUM_DATA_BLOCKS,
                "blocks_free": blocks_free,
                "files": files, "dirs": dirs}

    @_locked
    def save(self, image_path=None):
        path = image_path or self.image_path
        if not path:
            raise FSError("no image path")
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(self.disk)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)                  # never leaves a half-written image

    @_locked
    def load(self, image_path):
        try:
            with open(image_path, "rb") as f:
                raw = f.read()
        except OSError as e:
            raise FSError("cannot read image: %s" % e.strerror)
        if len(raw) != IMAGE_SIZE:
            raise FSError("corrupt image: size is %d bytes, expected %d"
                          % (len(raw), IMAGE_SIZE))
        if struct.unpack_from(_SUPER_FMT, raw, 0) != _SUPER:
            raise FSError("corrupt image: bad superblock")
        self.disk = bytearray(raw)             # only replaced once it is valid

    # ---- consistency check (our fsck) -------------------------------------
    @_locked
    def check(self):
        """Return a list of problems (empty list = consistent)."""
        P = []
        if struct.unpack_from(_SUPER_FMT, self.disk, 0) != _SUPER:
            P.append("superblock does not match the expected layout")
        used = [bool(self._bit_get(INODE_BITMAP_BLOCK, n)) for n in range(NUM_INODES)]
        if not used[ROOT]:
            P.append("root inode is not marked used")
        owner = {}                               # block -> inode that owns it
        refs = [0] * NUM_INODES                  # directory entries pointing at each inode
        children = {}
        for n in range(NUM_INODES):
            ino = self._get_inode(n)
            if not used[n]:
                if ino.type != FREE:
                    P.append("inode %d is free in the bitmap but has type %d" % (n, ino.type))
                continue
            if ino.type not in (FILE, DIR):
                P.append("inode %d is used but has type %d" % (n, ino.type))
                continue
            if n == ROOT and ino.type != DIR:
                P.append("root is not a directory")
            data = [b for b in ino.direct if b]
            pointer = ino.indirect
            if pointer:
                if ino.type == DIR:
                    P.append("directory inode %d has an indirect block" % n)
                if DATA_START <= pointer < NUM_BLOCKS:
                    data += [b for b in struct.unpack_from(
                        "<%dI" % PTRS_PER_BLOCK, self.disk, pointer * BLOCK_SIZE) if b]
                else:
                    P.append("inode %d has bad indirect block %d" % (n, pointer))
                    pointer = 0
            bad = False
            for b in data + ([pointer] if pointer else []):
                if not DATA_START <= b < NUM_BLOCKS:
                    P.append("inode %d points at invalid block %d" % (n, b))
                    bad = True
                elif b in owner:
                    P.append("block %d is used by inode %d and inode %d" % (b, owner[b], n))
                else:
                    owner[b] = n
            if ino.type == FILE:
                if ino.size > MAX_FILE_SIZE:
                    P.append("inode %d size %d is above the maximum" % (n, ino.size))
                elif _ceil_div(ino.size, BLOCK_SIZE) != len(data):
                    P.append("inode %d: size %d needs %d blocks but has %d"
                             % (n, ino.size, _ceil_div(ino.size, BLOCK_SIZE), len(data)))
                if (len(data) > N_DIRECT) != bool(pointer):
                    P.append("inode %d: pointer block does not match its block count" % n)
            elif not bad:
                kids = []
                for off in self._dir_slots(ino):
                    name = self._slot_name(off)
                    if not name:
                        continue
                    c = self._slot_inum(off)
                    if not 0 <= c < NUM_INODES or not used[c]:
                        P.append("directory %d: entry %r points at unused inode %d"
                                 % (n, name, c))
                        continue
                    refs[c] += 1
                    kids.append(c)
                children[n] = kids
        for n in range(NUM_INODES):
            if used[n] and n != ROOT and refs[n] != 1:
                P.append("inode %d is referenced by %d directory entries" % (n, refs[n]))
        if refs[ROOT]:
            P.append("root is referenced by a directory entry")
        seen, stack = set(), [ROOT]              # everything must hang off the root
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(children.get(cur, []))
        for n in range(NUM_INODES):
            if used[n] and n not in seen:
                P.append("inode %d is not reachable from the root" % n)
        marked = {b for b in range(NUM_BLOCKS) if self._bit_get(DATA_BITMAP_BLOCK, b)}
        expected = set(range(DATA_START)) | set(owner)
        for b in sorted(expected - marked):
            P.append("block %d is in use but free in the data bitmap" % b)
        for b in sorted(marked - expected):
            P.append("block %d is marked used but nothing owns it (leak)" % b)
        return P
