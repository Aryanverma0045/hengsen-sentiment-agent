#!/usr/bin/env python3
"""Generate the cached sample dataset that ships with the repo.

Everything here is SYNTHETIC. Prices are a seeded random walk with a small,
deliberate sentiment -> next-day-return link so the model has a signal to find;
posts and news are templated text whose tone follows the same latent sentiment
series. That makes the pipeline demonstrable offline and makes the reported
metrics an honest measure of *the pipeline*, not of any real market edge.

Run:  python scripts/generate_sample_data.py [--seed 20261213]
"""
from __future__ import annotations

import argparse
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.utils import repo_path, write_jsonl  # noqa: E402

START_PRICE = {
    "0700.HK": 380.0, "9988.HK": 118.0, "3690.HK": 142.0, "1299.HK": 64.5, "0005.HK": 78.2,
    "005930.KS": 78000, "000660.KS": 212000, "035420.KS": 205000, "005380.KS": 243000, "051910.KS": 318000,
}
DAILY_VOL = {"0700.HK": 0.017, "9988.HK": 0.022, "3690.HK": 0.026, "1299.HK": 0.014, "0005.HK": 0.012,
             "005930.KS": 0.016, "000660.KS": 0.024, "035420.KS": 0.019, "005380.KS": 0.017, "051910.KS": 0.021}

TEMPLATES = {
    "zh-Hant": {
        "bull": ["{kw} 今日走勢強勁，突破阻力位，睇好後市 🚀",
                 "{kw} 業績好過預期，大行上調目標價，繼續持有",
                 "{kw} 撈底時機到，短線反彈在望 📈",
                 "{kw} 獲北水增持，利好盡出，強勢未改"],
        "bear": ["{kw} 跌穿支持位，弱勢未止，沽空為主 📉",
                 "{kw} 利空消息不斷，業績差過預期，止蝕離場",
                 "{kw} 目標價下調，資金流出，睇淡後市",
                 "{kw} 有大行唱淡，短線或再急跌"],
        "neutral": ["{kw} 今日成交一般，觀望為主",
                    "{kw} 橫行格局，等方向再算",
                    "{kw} 消息面平淡，留意成交變化"],
    },
    "ko": {
        "bull": ["{kw} 오늘 급등, 신고가 경신 기대 🚀",
                 "{kw} 실적호조에 목표가상향, 매수세 유입",
                 "{kw} 저점매수 기회, 반등 임박 📈",
                 "{kw} 수주 호재로 강세 지속"],
        "bear": ["{kw} 악재로 급락, 손절 물량 출회 📉",
                 "{kw} 실적부진에 목표가하향, 매도 우위",
                 "{kw} 공매도 확대, 약세 지속",
                 "{kw} 조사 이슈로 투자심리 위축"],
        "neutral": ["{kw} 거래량 부진, 관망세",
                    "{kw} 횡보 중, 방향성 없음",
                    "{kw} 재료 부재로 눈치보기 장세"],
    },
}
NEWS = {
    "bull": ["{name} shares climb as brokerages lift targets on margin recovery",
             "{name} beats quarterly estimates, buyback lifts sentiment",
             "{name} rallies on strong demand outlook"],
    "bear": ["{name} slides after profit warning and downgrade",
             "{name} falls as regulator opens probe",
             "{name} weak guidance drags shares lower"],
    "neutral": ["{name} trades flat ahead of results",
                "{name} holds steady as investors await guidance"],
}
AUTHORS_HK = ["股壇長毛", "小炒王", "港股阿伯", "牛熊一線", "散戶阿明", "期指高手", "北水追蹤", "價值投資者"]
AUTHORS_KR = ["개미투자자", "주식초보", "삼전홀더", "단타장인", "가치투자", "한강뷰", "배당러버", "차트분석"]
OUTLETS = ["Reuters", "Bloomberg", "AAStocks News", "HK01 Finance", "Yonhap", "Korea Herald", "MarketWatch Asia"]


def business_days(start: datetime, end: datetime) -> list[datetime]:
    days, cur = [], start
    while cur <= end:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--end", default="2026-12-11")
    ap.add_argument("--years", type=float, default=1.0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cfg = load_config()
    end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    start = end - timedelta(days=int(365 * args.years))
    days = business_days(start, end)
    print(f"generating {len(days)} business days {days[0].date()} .. {days[-1].date()}")

    prices_dir = repo_path("data", "sample", "prices")
    prices_dir.mkdir(parents=True, exist_ok=True)

    post_files = {sid: [] for sid in ["lihkg", "aastocks", "naver_finance", "blind"]}
    news_rows: list[dict] = []
    latent: dict[str, list[float]] = {}
    news_counter = 0

    for exchange_id, ex in cfg.exchanges.items():
        lang = "zh-Hant" if exchange_id == "hk" else "ko"
        sources = cfg.sources_for(exchange_id)
        for asset in ex.assets:
            price = float(START_PRICE.get(asset.ticker, 100.0))
            vol = DAILY_VOL.get(asset.ticker, 0.02)
            s = 0.0
            series = []
            rows: list[dict] = []
            for i, day in enumerate(days):
                s = 0.62 * s + rng.gauss(0, 0.55)
                s = max(-1.0, min(1.0, s))
                ret = 0.0002 + 0.0055 * (series[-1] if series else s) + rng.gauss(0, vol)
                prev_close = price
                close = max(0.5, prev_close * (1 + ret))
                gap = rng.gauss(0, vol * 0.25)
                open_ = max(0.5, prev_close * (1 + gap))
                hi = max(open_, close) * (1 + abs(rng.gauss(0, vol * 0.4)))
                lo = min(open_, close) * (1 - abs(rng.gauss(0, vol * 0.4)))
                base_vol = 8_000_000 if exchange_id == "hk" else 12_000_000
                volume = int(base_vol * (0.6 + 2.2 * abs(ret) / vol) * math.exp(rng.gauss(0, 0.35)))
                rnd = 2 if exchange_id == "hk" else 0
                row = {
                    "date": day.strftime("%Y-%m-%d"),
                    "open": round(open_, rnd), "high": round(hi, rnd),
                    "low": round(lo, rnd), "close": round(close, rnd),
                    "volume": volume,
                }
                rows.append(row)
                series.append(s)
                price = close
                # --- posts for the most recent 140 calendar days -----------
                if day >= end - timedelta(days=140):
                    for source in sources:
                        n = max(0, int(rng.gauss(2.4 + 2.6 * abs(s), 1.1)))
                        for k in range(n):
                            tone = "bull" if rng.random() < 0.5 + 0.32 * s else ("bear" if rng.random() < 0.62 - 0.3 * s else "neutral")
                            kw = rng.choice(asset.keywords)
                            text = rng.choice(TEMPLATES[lang][tone]).format(kw=kw)
                            if rng.random() < 0.35:
                                text += " " + rng.choice(["#港股", "#長線", "#短炒"] if lang == "zh-Hant" else ["#주식", "#단타", "#실적"])
                            hour = rng.randint(0, 8) if exchange_id == "hk" else rng.randint(0, 7)
                            ts = day.replace(hour=hour, minute=rng.randint(0, 59), second=rng.randint(0, 59))
                            followers = 0 if source.id in {"lihkg", "aastocks"} else int(math.exp(rng.gauss(5.2, 1.4)))
                            likes = int(abs(rng.gauss(6 + 18 * abs(s), 7)))
                            comments = int(abs(rng.gauss(3 + 9 * abs(s), 4)))
                            post_files[source.id].append(
                                make_post(source.id, asset, text, ts, followers, likes, comments, len(post_files[source.id]) + 1, exchange_id, rng)
                            )
                # --- news every few days ----------------------------------
                if i > 2 and rng.random() < 0.45:
                    tone = "bull" if rng.random() < 0.5 + 0.35 * series[-2] else ("bear" if rng.random() < 0.6 - 0.3 * series[-2] else "neutral")
                    title = rng.choice(NEWS[tone]).format(name=asset.name)
                    ts = day.replace(hour=rng.randint(1, 9), minute=rng.randint(0, 59))
                    news_counter += 1
                    news_rows.append({
                        "id": f"exa-sample-{news_counter:05d}",
                        "ticker": asset.ticker,
                        "title": title,
                        "published_at": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "source": rng.choice(OUTLETS),
                        "url": f"https://example.com/{asset.ticker.replace('.', '-').lower()}/news/{news_counter}",
                        "text": title + ". " + rng.choice([
                            "Analysts pointed to sentiment and fund flows.",
                            "Volume was above the 20-day average.",
                            "The move was attributed to sector rotation.",
                            "Traders are watching the next earnings print.",
                        ]),
                        "score": round(rng.uniform(0.4, 0.95), 3),
                    })
            df = pd.DataFrame(rows)
            df.to_csv(prices_dir / f"{asset.ticker}.csv", index=False)
            latent[asset.ticker] = series
            print(f"  {asset.ticker:<11} rows={len(df):<4} last_close={df['close'].iloc[-1]}")

    for sid, rows in post_files.items():
        rows.sort(key=lambda r: r["timestamp_sort"])
        for r in rows:
            r.pop("timestamp_sort", None)
        write_jsonl(repo_path("data", "sample", f"posts_{sid}.jsonl"), rows)
        print(f"wrote posts_{sid}.jsonl rows={len(rows)}")
    news_rows.sort(key=lambda r: r["published_at"])
    write_jsonl(repo_path("data", "sample", "news_exa.jsonl"), news_rows)
    print(f"wrote news_exa.jsonl rows={len(news_rows)}")


def make_post(source_id, asset, text, ts, followers, likes, comments, n, exchange_id, rng):
    base = {"timestamp_sort": ts.strftime("%Y-%m-%dT%H:%M:%SZ")}
    if source_id == "lihkg":
        base.update({
            "postId": f"lihkg-{n:06d}",
            "createTime": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "title": text.split("，")[0][:40],
            "content": text,
            "likeCount": likes,
            "replyCount": comments,
            "author": {"nickname": rng.choice(AUTHORS_HK), "followerCount": 0},
            "url": f"https://lihkg.com/thread/{100000 + n}",
        })
    elif source_id == "aastocks":
        base.update({
            "articleId": f"aastocks-{n:06d}",
            "publishTime": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "title": text.split("，")[0][:40],
            "content": text,
            "likeCount": likes,
            "commentCount": comments,
            "author": rng.choice(AUTHORS_HK),
            "authorFollowerCount": 0,
            "url": f"https://www.aastocks.com/forum/{200000 + n}",
        })
    elif source_id == "naver_finance":
        base.update({
            "id": f"naver-{n:06d}",
            "writeDate": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "title": text.split(",")[0][:40],
            "content": text,
            "likeCount": likes,
            "commentCount": comments,
            "writerId": f"user{rng.randint(1000, 9999)}",
            "writerFanCount": followers,
            "url": f"https://finance.naver.com/item/board_read.naver?nid={300000 + n}",
        })
    else:  # blind
        base.update({
            "postId": f"blind-{n:06d}",
            "createdAt": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "title": text.split(",")[0][:40],
            "content": text,
            "likeCount": likes,
            "commentCount": comments,
            "authorName": rng.choice(AUTHORS_KR),
            "authorFollowerCount": followers,
            "url": f"https://www.teamblind.com/post/{400000 + n}",
        })
    return base


if __name__ == "__main__":
    main()
