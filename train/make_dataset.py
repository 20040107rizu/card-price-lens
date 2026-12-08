"""カード位置を見つけるAI（YOLO）の練習用写真を作る。

ショーケースのように、カードを段ごとに並べ、右のカードが左のカードの上に、
下の段が上の段の上に重なるように置く（実物の写真と同じ重なり方）。
正解の枠は「カード本来の大きさの枠」（隠れている部分も含む）。
店のショーケースに似せた写真も混ぜる：棚の横線・アクリルの台・横の金網・空のケース、
カードに貼った黄色い値札やバーコードのシール、ななめから撮ったゆがみ。

  python train/make_dataset.py <カード画像フォルダ> <出力フォルダ> <枚数>
"""
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

SRC, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
IMG_W, IMG_H = 640, 480
RATIO = 88 / 63

random.seed(int(os.environ.get('SEED', 1)))
files = sorted(f for f in os.listdir(SRC) if f.endswith('.webp'))
cards = []
for f in files:
    im = Image.open(os.path.join(SRC, f)).convert('RGB').resize((150, 210), Image.BILINEAR)
    cards.append(im)
print('cards', len(cards))

try:
    FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 40)
except OSError:
    FONT = ImageFont.load_default()


def showcase_bg():
    """店のショーケース：白〜灰色の棚、横の線（段）、アクリルの台、横の金網、空のケース"""
    v = random.randint(150, 235)
    im = Image.new('RGB', (IMG_W, IMG_H), (v, v + random.randint(-6, 6), v + random.randint(0, 12)))
    d = ImageDraw.Draw(im)
    gap = random.randint(6, 18)
    for y in range(random.randint(0, gap), IMG_H, gap):  # 細い横線（すのこ状の壁）
        c = v - random.randint(10, 35)
        d.line([(0, y), (IMG_W, y)], fill=(c, c, c + 4), width=1)
    for _ in range(random.randint(0, 6)):  # 段の棚板
        y = random.randint(0, IMG_H)
        c = random.randint(90, 200)
        d.rectangle([0, y, IMG_W, y + random.randint(2, 6)], fill=(c, c, c))
    if random.random() < 0.5:  # 横の金網・ふち
        x0 = random.choice([random.randint(-40, 60), random.randint(IMG_W - 100, IMG_W)])
        st = random.randint(8, 20)
        for k in range(0, 160, st):
            d.line([(x0 + k, 0), (x0 + k, IMG_H)], fill=(110, 110, 115), width=2)
        for y in range(0, IMG_H, st):
            d.line([(x0, y), (x0 + 160, y)], fill=(110, 110, 115), width=2)
    for _ in range(random.randint(0, 6)):  # 空のアクリルケース（カードではない）
        w = random.randint(30, 110)
        h = int(w * RATIO * random.uniform(0.9, 1.1))
        x, y = random.randint(0, IMG_W), random.randint(0, IMG_H)
        c = v + random.randint(5, 20)
        d.rectangle([x, y, x + w, y + h], outline=(c, c, c), width=2)
    if random.random() < 0.3:  # 縦書きの案内の紙
        x = random.randint(0, IMG_W - 40)
        d.rectangle([x, random.randint(0, 200), x + random.randint(20, 40), random.randint(250, IMG_H)], fill=(245, 245, 245))
    return im


def background():
    kind = random.random()
    if kind < 0.45:  # 赤や色のついたマットに数字の印刷（実物の写真のような）
        base = random.choice([(205, 80, 70), (190, 60, 60), (40, 90, 160), (30, 120, 80), (220, 200, 190), (60, 60, 70)])
        im = Image.new('RGB', (IMG_W, IMG_H), tuple(int(c + random.randint(-20, 20)) for c in base))
        d = ImageDraw.Draw(im)
        for _ in range(random.randint(5, 25)):
            col = tuple(max(0, min(255, c + random.choice([-90, 60]))) for c in base)
            d.text((random.randint(-20, IMG_W), random.randint(-20, IMG_H)), str(random.choice([1, 2, 10, 30, 50, 100, 150, 500, 1000])), fill=col, font=FONT)
    elif kind < 0.75:  # 暗い／明るい単色
        v = random.choice([random.randint(10, 60), random.randint(180, 245)])
        im = Image.new('RGB', (IMG_W, IMG_H), (v, v + random.randint(-10, 10), v + random.randint(-10, 10)))
    else:  # 木目っぽい・ノイズ
        arr = np.random.randint(0, 255, (IMG_H // 8, IMG_W // 8, 3), dtype=np.uint8)
        im = Image.fromarray(arr).resize((IMG_W, IMG_H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(6))
    return im


def stickers(im):
    """黄色い値札・バーコードのシール"""
    w, h = im.size
    d = ImageDraw.Draw(im)
    if random.random() < 0.6:
        tw, th = int(w * random.uniform(0.3, 0.55)), int(h * random.uniform(0.07, 0.13))
        x, y = random.randint(0, max(0, w - tw)), random.randint(int(h * 0.1), max(int(h * 0.1) + 1, h - th))
        d.rectangle([x, y, x + tw, y + th], fill=(random.randint(235, 255), random.randint(225, 245), random.randint(0, 60)))
        for k in range(random.randint(3, 6)):
            xx = x + 2 + k * max(2, tw // 7)
            d.line([(xx, y + 2), (xx, y + th - 2)], fill=(30, 30, 30), width=1)
    if random.random() < 0.2:
        tw, th = int(w * random.uniform(0.5, 0.9)), int(h * random.uniform(0.15, 0.3))
        x, y = random.randint(0, max(0, w - tw)), random.randint(0, max(0, h - th))
        d.rectangle([x, y, x + tw, y + th], fill=(245, 245, 245))
        for k in range(x + 3, x + tw - 3, 2):
            if random.random() < 0.6:
                d.line([(k, y + 3), (k, y + th // 2)], fill=(20, 20, 20), width=1)
    return im


def card_image(w, h):
    im = random.choice(cards).resize((w, h), Image.BILINEAR)
    im = ImageEnhance.Brightness(im).enhance(random.uniform(0.7, 1.25))
    im = ImageEnhance.Contrast(im).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.6:  # スリーブ／ローダーのふち
        pad = max(1, int(w * random.uniform(0.01, 0.06)))
        col = random.choice([(230, 230, 235), (20, 20, 25), (200, 205, 215)])
        sl = Image.new('RGB', (w + 2 * pad, h + 2 * pad), col)
        sl.paste(im, (pad, pad))
        im = sl.resize((w, h), Image.BILINEAR)
    if SHOP:
        im = stickers(im)
    return im


def glare(im):
    ov = Image.new('L', im.size, 0)
    d = ImageDraw.Draw(ov)
    for _ in range(random.randint(0, 3)):
        x = random.randint(0, IMG_W)
        wdt = random.randint(20, 160)
        d.polygon([(x, 0), (x + wdt, 0), (x + wdt - 300, IMG_H), (x - 300, IMG_H)], fill=random.randint(30, 110))
    ov = ov.filter(ImageFilter.GaussianBlur(25))
    white = Image.new('RGB', im.size, (255, 255, 255))
    return Image.composite(white, im, ov)


SHOP = False


def perspective(im, boxes):
    """ななめから撮ったようにゆがめる（枠は4つの角を移した外接枠）"""
    dx, dy = IMG_W * random.uniform(0, 0.12), IMG_H * random.uniform(0, 0.12)
    src = [(0, 0), (IMG_W, 0), (IMG_W, IMG_H), (0, IMG_H)]
    dst = [(random.uniform(0, dx), random.uniform(0, dy)), (IMG_W - random.uniform(0, dx), random.uniform(0, dy)),
           (IMG_W - random.uniform(0, dx), IMG_H - random.uniform(0, dy)), (random.uniform(0, dx), IMG_H - random.uniform(0, dy))]
    def coeffs(a, b):  # b の点 → a の点（PIL は出力→入力の向き）
        m = []
        for (x, y), (u, v) in zip(a, b):
            m.append([u, v, 1, 0, 0, 0, -x * u, -x * v])
            m.append([0, 0, 0, u, v, 1, -y * u, -y * v])
        return np.linalg.solve(np.array(m, float), np.array(a, float).reshape(8))
    c = coeffs(src, dst)
    fill = im.getpixel((IMG_W // 2, 2))
    out = im.transform((IMG_W, IMG_H), Image.PERSPECTIVE, tuple(c), Image.BILINEAR, fillcolor=fill)
    f = coeffs(dst, src)  # 入力 → 出力
    def fwd(x, y):
        z = f[6] * x + f[7] * y + 1
        return ((f[0] * x + f[1] * y + f[2]) / z, (f[3] * x + f[4] * y + f[5]) / z)
    nb = []
    for x1, y1, x2, y2 in boxes:
        pts = [fwd(x1, y1), fwd(x2, y1), fwd(x2, y2), fwd(x1, y2)]
        nb.append((min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)))
    return out, nb


def make_one():
    global SHOP
    SHOP = random.random() < float(os.environ.get('SHOP_RATIO', 0))
    im = showcase_bg() if SHOP else background()
    boxes = []
    cw = int(random.uniform(38, 120))
    ch = int(cw * RATIO)
    layout = random.random()
    overlap_x = layout < (0.35 if SHOP else 0.75)  # 横に重ねる
    y = random.randint(-ch // 3, 30)
    row_step = ch * (random.uniform(0.5, 0.95) if layout < (0.4 if SHOP else 0.8) else random.uniform(1.02, 1.3))
    tilt = random.uniform(-0.06, 0.06)  # 段ごとに少し傾く
    while y < IMG_H - ch * 0.25:
        x = random.randint(-cw // 2, 40)
        while x < IMG_W - cw * 0.3:
            w = int(cw * random.uniform(0.97, 1.03))
            h = int(w * RATIO)
            ang = random.uniform(-3, 3)
            c = card_image(w, h).convert('RGBA')
            c = c.rotate(ang, expand=True, resample=Image.BILINEAR)
            yy = int(y + x * tilt + random.uniform(-3, 3))
            im.paste(c, (x, yy), c)
            # 回転後の外接枠を正解にする
            bw, bh = c.size
            boxes.append((x, yy, x + bw, yy + bh))
            step = cw * (random.uniform(0.22, 1.0) if overlap_x else random.uniform(1.02, 1.25))
            if random.random() < (0.15 if SHOP else 0.08):
                step += cw * random.uniform(0.3, 1.0) * (3 if SHOP and random.random() < 0.3 else 1)  # ところどころすき間（空いた場所）
            x += int(step)
        y += int(row_step)
    if SHOP and random.random() < 0.6:
        im, boxes = perspective(im, boxes)
    im = glare(im)
    if random.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
    # 正解：写真の中に1割以上入っているカードだけ（はみ出しは切る）
    labels = []
    for x1, y1, x2, y2 in boxes:
        cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(IMG_W, x2), min(IMG_H, y2)
        if cx2 - cx1 < 6 or cy2 - cy1 < 6:
            continue
        if (cx2 - cx1) * (cy2 - cy1) < 0.1 * (x2 - x1) * (y2 - y1):
            continue
        labels.append(((cx1 + cx2) / 2 / IMG_W, (cy1 + cy2) / 2 / IMG_H, (cx2 - cx1) / IMG_W, (cy2 - cy1) / IMG_H))
    return im, labels


for split, n in (('train', N), ('val', max(50, N // 15))):
    os.makedirs(f'{OUT}/images/{split}', exist_ok=True)
    os.makedirs(f'{OUT}/labels/{split}', exist_ok=True)
    for i in range(n):
        im, labels = make_one()
        q = random.randint(55, 92)
        im.save(f'{OUT}/images/{split}/{i:05d}.jpg', quality=q)
        with open(f'{OUT}/labels/{split}/{i:05d}.txt', 'w') as f:
            for cx, cy, w, h in labels:
                f.write(f'0 {cx:.5f} {cy:.5f} {w:.5f} {h:.5f}\n')
        if i % 500 == 0:
            print(split, i)

with open(f'{OUT}/data.yaml', 'w') as f:
    f.write(f'path: {os.path.abspath(OUT)}\ntrain: images/train\nval: images/val\nnames:\n  0: card\n')
print('done')
