# LJ38 MCMC サンプル生成

画像の式に合わせた Lennard-Jones 系の MCMC (Metropolis) サンプラーです。LJ38 (N=38) をデフォルトにしてあります。

## モデル
ペアポテンシャル:

```
V(r) = (r_m / r)^12 - 2 (r_m / r)^6
```

全エネルギーは二重カウントを避け、

```
U(x) = (epsilon / tau) * sum_{i<j} V(d_ij)
```

として実装しています（画像の式の 1/2 と i,j の二重和に相当）。`tau` は温度スケールとして扱っています。

## 使い方

### すぐ試す (軽めの設定)
```
python lj_mcmc.py --samples 2000 --burnin 10000 --thin 5 --step-size 0.15 --adapt
```

### 画像に近い設定 (重いので時間注意)
```
python lj_mcmc.py --chains 1000 --burnin 200000 --samples 10000 --thin 1 --step-size 0.12 --adapt --output outputs_lj38
```

### 温度を下げて凝集を強くしたい場合
```
python lj_mcmc.py --tau 0.2 --step-size 0.08 --adapt
```

## 出力
- `chains=1` のとき: `--output` で指定した `.npz` を1つ生成
- `chains>1` のとき: ディレクトリに `chain_XXXX.npz` と `summary.json` を生成

`.npz` には以下が入ります。
- `positions`: 形状 `(samples, 38, 3)`
- `energies`: 形状 `(samples,)`
- `meta`: JSON 文字列 (パラメータ・受理率など)

## 実装上のポイント
- 1 ステップのエネルギー差分は「動かした粒子と他粒子の相互作用のみ」計算するため O(N) です。
- `--adapt` を付けると burn-in 中に受理率を見ながらステップサイズを自動調整します。

## 依存
- numpy
- numba (JIT コンパイル)

### uv を使う場合
```
uv venv
uv sync
```

### pip を使う場合
```
pip install -r /Users/koshizuka/Documents/lj_mcmc/requirements.txt
```

## JIT (Numba)
- 既定で JIT を有効にしています。無効化したい場合は `--no-jit` を指定してください。
- 初回起動時にコンパイル時間がかかります（プロセスごとに1回）。長い実行ほど効果が出ます。

## 並列実行（CPU, multiprocessing）

```
python3 /Users/koshizuka/Documents/lj_mcmc/lj_mcmc.py --chains 8 --parallel --workers 8 --output /Users/koshizuka/Documents/lj_mcmc/outputs_lj38
```

- `--parallel` を付けるとチェーン単位で並列化します。
- `--workers` はプロセス数。CPUコア数程度が目安です。

## 短いテスト
```
cd /Users/koshizuka/Documents/lj_mcmc
python3 -m unittest tests.test_smoke
```

もしくは:
```
python3 /Users/koshizuka/Documents/lj_mcmc/tests/test_smoke.py
```
