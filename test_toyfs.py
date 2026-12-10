
import os
import tempfile
import threading
import unittest

import toyfs
from toyfs import ToyFS, FSError


class Base(unittest.TestCase):
    def setUp(self):
        self.fs = ToyFS()
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        self.assertEqual(self.fs.check(), [])

    def img(self):
        return os.path.join(self.tmp, "disk.img")

    def blocks_used(self, path):
        s = self.fs.stat(path)
        return len(s["blocks"]) + (1 if s["pointer_block"] else 0)

    def assertFails(self, msg, func, *args):
        """The call must raise FSError(msg) and leave the disk byte-identical."""
        before = bytes(self.fs.disk)
        with self.assertRaises(FSError) as cm:
            func(*args)
        self.assertEqual(str(cm.exception), msg)
        self.assertEqual(bytes(self.fs.disk), before, "disk changed after failed command")


class TestBasics(Base):
    def test_fresh_disk(self):
        s = self.fs.fsstat()
        self.assertEqual((s["inodes_used"], s["blocks_used"], s["files"], s["dirs"]),
                         (1, 1, 0, 1))
        self.assertEqual(s["blocks_total"], 237)

    def test_lecture_example(self):
        fs = self.fs
        fs.mkdir("/docs")
        fs.write("/docs/a.txt", "hello")
        fs.write("/notes.txt", b"x" * 600)
        self.assertEqual(fs.ls("/"), [("docs/", 0), ("notes.txt", 600)])
        st = fs.stat("/notes.txt")
        self.assertEqual((st["inode"], st["size"], st["blocks"]), (3, 600, [22, 23, 24]))
        s = fs.fsstat()
        self.assertEqual((s["inodes_used"], s["blocks_used"], s["files"], s["dirs"]),
                         (4, 6, 2, 2))
        fs.rm("/docs/a.txt")
        s = fs.fsstat()
        self.assertEqual((s["inodes_used"], s["blocks_used"]), (3, 5))
        fs.write("/big.bin", b"y" * 3000)
        st = fs.stat("/big.bin")
        self.assertEqual(st["inode"], 2)
        self.assertEqual(len(st["blocks"]), 12)
        self.assertIsNotNone(st["pointer_block"])
        s = fs.fsstat()
        self.assertEqual((s["inodes_used"], s["blocks_used"]), (4, 18))

    def test_exercise(self):
        fs = self.fs
        fs.mkdir("/a")
        fs.write("/a/x", b"a" * 300)
        fs.write("/y", b"b" * 2600)
        st = fs.stat("/y")
        self.assertEqual(st["blocks"], list(range(23, 34)))
        self.assertEqual(st["pointer_block"], 34)
        s = fs.fsstat()
        self.assertEqual((s["inodes_used"], s["blocks_used"], s["files"], s["dirs"]),
                         (4, 16, 2, 2))

    def test_cat_trims_to_size(self):
        self.fs.write("/f", b"z" * 300)
        self.assertEqual(self.fs.read("/f"), b"z" * 300)

    def test_content_roundtrip_all_sizes(self):
        for n in (0, 1, 255, 256, 257, 2560, 2561, 5000, toyfs.MAX_FILE_SIZE):
            data = bytes((i * 7) % 256 for i in range(n))
            self.fs.write("/f", data)
            self.assertEqual(self.fs.read("/f"), data, n)

    def test_replace_does_not_leak(self):
        self.fs.write("/f", b"a" * 5000)
        self.fs.write("/f", b"b" * 10)
        self.assertEqual(self.fs.fsstat()["blocks_used"], 2)       # root + 1
        self.fs.write("/f", b"c" * 6000)
        self.assertEqual(self.fs.fsstat()["blocks_used"], 1 + 24 + 1)
        self.assertEqual(self.fs.fsstat()["files"], 1)

    def test_empty_file(self):
        self.fs.write("/e", b"")
        self.assertEqual(self.fs.read("/e"), b"")
        self.assertEqual(self.fs.stat("/e")["blocks"], [])

    def test_rm_dir(self):
        self.fs.mkdir("/d")
        self.fs.rm("/d")
        s = self.fs.fsstat()
        self.assertEqual((s["inodes_used"], s["blocks_used"]), (1, 1))

    def test_ls_file_and_name_limit(self):
        self.fs.write("/" + "n" * 28, b"hi")
        self.assertEqual(self.fs.ls("/" + "n" * 28), [("n" * 28, 2)])
        self.assertFails("name too long", self.fs.write, "/" + "n" * 29, b"x")


class TestErrors(Base):
    def test_required_errors_leave_disk_unchanged(self):
        fs = self.fs
        fs.mkdir("/d")
        fs.write("/d/f", b"data")
        self.assertFails("exists", fs.mkdir, "/d")
        self.assertFails("exists", fs.mkdir, "/")
        self.assertFails("exists", fs.mkdir, "/d/f")
        self.assertFails("not found", fs.mkdir, "/nope/x")
        self.assertFails("not found", fs.read, "/nope")
        self.assertFails("not found", fs.rm, "/d/nope")
        self.assertFails("not found", fs.write, "/nope/x", b"1")
        self.assertFails("not a directory", fs.mkdir, "/d/f/x")
        self.assertFails("not a directory", fs.read, "/d/f/x")
        self.assertFails("not a directory", fs.write, "/d/f/x", b"1")
        self.assertFails("directory not empty", fs.rm, "/d")
        self.assertFails("file too large", fs.write, "/big", b"x" * (toyfs.MAX_FILE_SIZE + 1))
        self.assertFails("file too large", fs.write, "/d/f", b"x" * (toyfs.MAX_FILE_SIZE + 1))

    def test_other_errors(self):
        self.fs.mkdir("/d")
        self.assertFails("is a directory", self.fs.write, "/d", b"x")
        self.assertFails("is a directory", self.fs.read, "/d")
        self.assertFails("is a directory", self.fs.write, "/", b"x")
        self.assertFails("cannot remove root", self.fs.rm, "/")
        self.assertFails("invalid path", self.fs.mkdir, "relative")
        self.assertFails("invalid path", self.fs.mkdir, "/a/../b")

    def test_disk_full(self):
        fs = self.fs
        n = 0
        while True:
            try:
                fs.write("/f%d" % n, b"x" * toyfs.MAX_FILE_SIZE)
            except FSError as e:
                self.assertEqual(str(e), "disk full")
                break
            n += 1
        self.assertEqual(n, 3)
        self.assertEqual(fs.check(), [])
        self.assertFails("disk full", fs.write, "/another", b"x" * toyfs.MAX_FILE_SIZE)
        # failed write must not leave an empty file behind
        self.assertNotIn("another", [n for n, _ in fs.ls("/")])
        # delete, then write again
        fs.rm("/f0")
        fs.write("/again", b"y" * toyfs.MAX_FILE_SIZE)
        self.assertEqual(fs.read("/again"), b"y" * toyfs.MAX_FILE_SIZE)

    def test_disk_full_exact_fit_and_mkdir(self):
        fs = self.fs
        for i in range(3):
            fs.write("/f%d" % i, b"x" * toyfs.MAX_FILE_SIZE)     # 225 blocks, +1 root
        free = fs.fsstat()["blocks_free"]
        self.assertEqual(free, 237 - 1 - 225)
        fs.write("/rest", b"x" * ((free - 1) * 256))              # 10 blocks, no pointer
        fs.write("/rest2", b"x" * 256)                            # last block: exact fit
        self.assertEqual(fs.fsstat()["blocks_free"], 0)
        self.assertFails("disk full", fs.mkdir, "/d")
        self.assertFails("disk full", fs.write, "/more", b"x")

    def test_no_free_inodes(self):
        fs = self.fs
        for i in range(63):
            fs.write("/f%d" % i, b"x")
        self.assertEqual(fs.fsstat()["inodes_free"], 0)
        self.assertFails("no free inodes", fs.write, "/extra", b"x")
        self.assertFails("no free inodes", fs.mkdir, "/extradir")
        fs.write("/f0", b"replaced")                              # replace needs no inode
        fs.rm("/f1")
        fs.write("/extra", b"ok")


class TestBoundaries(Base):
    def test_boundary_sizes(self):
        cases = [(256, 1, 1), (257, 2, 2), (2560, 10, 10), (2561, 11, 12), (18944, 74, 75)]
        for size, data_blocks, total in cases:
            self.fs.write("/f", b"x" * size)
            s = self.fs.stat("/f")
            self.assertEqual(len(s["blocks"]), data_blocks, size)
            self.assertEqual(self.blocks_used("/f"), total, size)
            self.assertEqual(self.fs.fsstat()["blocks_used"], 1 + total, size)
            self.assertEqual(self.fs.check(), [])
            self.fs.rm("/f")
        self.assertFails("file too large", self.fs.write, "/f", b"x" * 18945)

    def test_directory_growth(self):
        for i in range(9):
            self.fs.write("/f%d" % i, b"x")
        self.assertEqual(len(self.fs.stat("/")["blocks"]), 2)
        s = self.fs.fsstat()
        self.assertEqual((s["inodes_used"], s["blocks_used"]), (10, 11))
        self.assertEqual(len(self.fs.ls("/")), 9)
        for i in range(9):
            self.assertEqual(self.fs.read("/f%d" % i), b"x")


class TestReuse(Base):
    def test_delete_recreate_returns_to_start(self):
        self.fs.mkdir("/d")
        start = self.fs.fsstat()
        for i in range(200):
            self.fs.write("/d/f", b"q" * (i * 37 % 4000))
            self.fs.write("/g", b"r" * 3000)
            self.fs.rm("/d/f")
            self.fs.rm("/g")
        self.assertEqual(self.fs.fsstat(), start)

    def test_many_directories(self):
        for i in range(30):
            self.fs.mkdir("/d%d" % i)
            self.fs.write("/d%d/f" % i, b"x" * i)
        for i in range(30):
            self.fs.rm("/d%d/f" % i)
            self.fs.rm("/d%d" % i)
        s = self.fs.fsstat()
        # directories do not shrink: only the root's own (grown) blocks remain
        self.assertEqual((s["inodes_used"], s["blocks_used"]),
                         (1, len(self.fs.stat("/")["blocks"])))


class TestPaths(Base):
    def test_slashes(self):
        self.fs.mkdir("//a//")
        self.fs.write("/a//f/", b"hi")
        self.assertEqual(self.fs.read("/a/f"), b"hi")
        self.assertEqual(self.fs.ls("/a/"), [("f", 2)])
        self.assertEqual(self.fs.stat("/")["type"], "dir")


class TestPersistence(Base):
    def test_save_load_roundtrip(self):
        fs = self.fs
        fs.mkdir("/d")
        fs.write("/d/small", b"hello")
        fs.write("/big", bytes(range(256)) * 10)
        fs.save(self.img())
        other = ToyFS(self.img())
        self.assertEqual(other.fsstat(), fs.fsstat())
        self.assertEqual(other.disk, fs.disk)
        self.assertEqual(other.read("/d/small"), b"hello")
        self.assertEqual(other.read("/big"), bytes(range(256)) * 10)
        self.assertEqual(other.check(), [])
        third = ToyFS()
        third.load(self.img())
        self.assertEqual(third.ls("/"), fs.ls("/"))

    def test_corrupt_image(self):
        self.fs.write("/keep", b"me")
        with open(self.img(), "wb") as f:
            f.write(b"short")
        with self.assertRaises(FSError) as cm:
            ToyFS(self.img())
        self.assertIn("corrupt image", str(cm.exception))
        before = bytes(self.fs.disk)
        with self.assertRaises(FSError):
            self.fs.load(self.img())
        self.assertEqual(bytes(self.fs.disk), before)          # old state survives
        with open(self.img(), "wb") as f:
            f.write(bytes(toyfs.IMAGE_SIZE))                  # right size, bad superblock
        with self.assertRaises(FSError):
            ToyFS(self.img())


class TestChecker(Base):
    """The checker has to actually catch bugs, so break the disk on purpose."""

    def setUp(self):
        super().setUp()
        self.fs.write("/f", b"x" * 600)

    def tearDown(self):
        pass                                                  # these tests break the disk

    def test_leak(self):
        self.fs.disk[toyfs.DATA_BITMAP_BLOCK * 256 + 20] |= 1  # block 160 marked, unowned
        self.assertTrue(any("leak" in p for p in self.fs.check()))

    def test_unmarked_block(self):
        b = self.fs.stat("/f")["blocks"][0]
        self.fs._bit_set(toyfs.DATA_BITMAP_BLOCK, b, 0)
        self.assertTrue(any("free in the data bitmap" in p for p in self.fs.check()))

    def test_wrong_size(self):
        ino = self.fs._get_inode(1)
        ino.size = 5000
        self.fs._put_inode(1, ino)
        self.assertTrue(self.fs.check())

    def test_orphan_inode(self):
        self.fs._bit_set(toyfs.INODE_BITMAP_BLOCK, 9, 1)
        self.assertTrue(self.fs.check())


class TestThreads(Base):
    def test_concurrent_writes(self):
        errors = []

        def worker(t):
            try:
                for i in range(15):
                    p = "/t%d" % t
                    self.fs.write(p, bytes([t]) * (i * 40))
                    self.assertEqual(self.fs.read(p), bytes([t]) * (i * 40))
                    self.fs.fsstat()
            except Exception as e:                            # noqa
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
