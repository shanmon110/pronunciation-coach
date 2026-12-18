"""个人档案的存储（SQLite）。

只保存分析结果的统计数字（哪个目标、多少次机会、多少次有问题、来自几段有效录音），
不保存录音，也不保存用户自己输入或说出的句子。身份只是浏览器里随机生成的匿名编号。
预设练习题（短练习、听辨课）会记下题目的编号（例如 ship），因为那是程序自带的内容，不是用户输入。

表结构的变化只增不改：旧记录的新字段是空值，读取时照常显示，缺的数字显示为"未有記錄"。
"""
import json
import sqlite3
import threading
import time


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS attempts (uid TEXT, ts REAL, kind TEXT, feature TEXT, opp INTEGER, err INTEGER)")
            self.db.execute("CREATE INDEX IF NOT EXISTS attempts_uid ON attempts (uid, ts)")
            self.db.execute("CREATE TABLE IF NOT EXISTS assessments (uid TEXT, ts REAL, result TEXT)")
            # 第二版新增：recs = 这一行来自几段有效录音；source = 预设题目的编号（自由输入的句子不记）
            have = {r[1] for r in self.db.execute("PRAGMA table_info(attempts)")}
            if "recs" not in have:
                self.db.execute("ALTER TABLE attempts ADD COLUMN recs INTEGER")
            if "source" not in have:
                self.db.execute("ALTER TABLE attempts ADD COLUMN source TEXT")
            # 听辨课的结果：kind = listen（听辨）| shadow（跟读后盲听自己）
            self.db.execute("CREATE TABLE IF NOT EXISTS lessons (uid TEXT, ts REAL, kind TEXT, pairs TEXT, total INTEGER, correct INTEGER)")

    def record(self, uid: str, kind: str, counts: dict, recs: dict | int | None = None, source: str | None = None):
        """counts: {目标: [机会, 问题]}；recs: 每个目标来自几段有效录音（整数表示每个目标都是这个数）。"""
        n = (lambda k: recs.get(k)) if isinstance(recs, dict) else (lambda k: recs)
        rows = [(uid, time.time(), kind, k, int(o), int(e), n(k), source) for k, (o, e) in counts.items() if o > 0]
        with self.lock, self.db:
            self.db.executemany("INSERT INTO attempts (uid, ts, kind, feature, opp, err, recs, source) VALUES (?,?,?,?,?,?,?,?)", rows)

    def record_lesson(self, uid: str, kind: str, pairs: str, total: int, correct: int):
        with self.lock, self.db:
            self.db.execute("INSERT INTO lessons VALUES (?,?,?,?,?,?)", (uid, time.time(), kind, pairs, int(total), int(correct)))

    def save_assessment(self, uid: str, result: dict):
        with self.lock, self.db:
            self.db.execute("INSERT INTO assessments VALUES (?,?,?)", (uid, time.time(), json.dumps(result, ensure_ascii=False)))

    def profile(self, uid: str) -> dict:
        day = "date(ts,'unixepoch','+8 hours')"
        with self.lock:
            a = self.db.execute("SELECT ts, result FROM assessments WHERE uid=? ORDER BY ts DESC LIMIT 1", (uid,)).fetchone()
            # count(recs) < count(*) 表示这一组里有旧记录（没有录音数）：这时不给出录音数，不从别的数字反推
            rows = self.db.execute(
                f"SELECT {day} d, kind, feature, sum(opp), sum(err), sum(recs), count(recs) = count(*), group_concat(DISTINCT source) "
                "FROM attempts WHERE uid=? GROUP BY d, kind, feature, source ORDER BY d, min(ts)", (uid,)).fetchall()
            last = self.db.execute("SELECT ts, kind, source, group_concat(feature) FROM attempts WHERE uid=? AND kind!='assess' "
                                   "AND ts=(SELECT max(ts) FROM attempts WHERE uid=? AND kind!='assess')", (uid, uid)).fetchone()
            lessons = self.db.execute(f"SELECT {day} d, kind, pairs, total, correct FROM lessons WHERE uid=? ORDER BY ts DESC LIMIT 12", (uid,)).fetchall()
        history = {}
        for d, kind, feature, opp, err, recs, complete, sources in rows:
            history.setdefault(feature, []).append({
                "day": d, "kind": kind, "opportunities": opp, "problems": err,
                "recordings": recs if complete else None, "sources": sources.split(",") if sources else []})
        out = {"assessment": a and {"ts": a[0], **json.loads(a[1])}, "history": history,
               "last_practice": last[0] if last and last[0] else None}
        if last and last[0]:
            out["last"] = {"ts": last[0], "kind": last[1], "source": last[2], "features": last[3].split(",")}
        if lessons:
            out["lessons"] = [{"day": d, "kind": k, "pairs": p, "total": t, "correct": c} for d, k, p, t, c in lessons]
        return out

    def delete(self, uid: str):
        with self.lock, self.db:
            self.db.execute("DELETE FROM attempts WHERE uid=?", (uid,))
            self.db.execute("DELETE FROM assessments WHERE uid=?", (uid,))
            self.db.execute("DELETE FROM lessons WHERE uid=?", (uid,))
