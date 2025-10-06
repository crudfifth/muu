# Muu — policy-agnostic base

> **“先入観や規定を持たない核（無）”**  
> 研究用の **倫理コード未埋め込み LLM**。ポリシーやスタイルは **後付けで合成** する前提。

---

## ミッション
- **能力最大化**：知識・言語運用・推論のコア能力だけを磨く。  
- **分離可能性**：安全・倫理・トーンは **外付け**（LoRA/Adapters/Classifier/RLHF）で自在にオン・オフ。  
- **再現性**：データ→前処理→学習→評価→アーティファクトの経路を **完全ログ化**。ベース重みは常に “素” を保存。

---

## 命名由来
- **Muu（ムー /muː/）＝ 無**  
  禅・仏教の「無」。判断・価値づけ前の **白紙の核**。外側から“形（ポリシー）”を与える設計と一致。  
- 表記：`Muu`（かわいさ重視）、初出では **Muu（ムー）** と併記。

---

## 設計ポリシー
1. **レイヤ分離**  
   - `muu-base`: ベースLM（拒否テンプレ・説教文・自己言及を *学習させない*）。  
   - `muu-policy-*`: 後付けポリシー（LoRA/Adapters/RLHF）。**合成/解除が可逆**。  
   - `muu-guard`: 入出力の外付け分類器（使う時だけ）。  
   - `muu-eval`: 能力・冗長率・“説教度=0” 等の評価スイート。

2. **データ衛生**  
   - 法令・ライセンス適合、PII最小化、出所トラッキング。  
   - **除去対象**：`As an AI language model`, `I can't assist with …` 等の拒否/説教フレーズ群、過剰自己言及。  
   - 明確に不適切な具体的手引き等はコーパスから排除（研究配慮）。

3. **SFTは最小**  
   - やる場合でも **“答え方の形”のみ**（結論→根拠→補足）。  
   - 倫理/拒否は **SFTに混ぜない**。

4. **可観測性**  
   - すべての実験に `run_id`, `data_hash`, `tokenizer_hash`, `cfg_hash` を付与。  
   - アーティファクトは `artifacts/<run_id>/…` に固定配置。

5. **非目的（Non-Goals）**  
   - ベースでの拒否/説教/安全講釈の埋め込み。  
   - 直ちに配布する製品づくり（研究内利用が前提）。

---

## リポ構成
```
muu/
├─ README.md
├─ data/ # 生データ置場（追跡はメタだけ）
│ └─ README_data.md
├─ datasets/ # クリーニング後のシャード（immutable）
├─ rules/ # クリーニング規則・NG n-grams・正規表現
│ ├─ refusal_ngrams.txt
│ └─ cleanup.yml
├─ tokenizer/
│ ├─ spm_train.py # SentencePiece/BPE 学習
│ └─ vocab/
├─ pretrain/
│ ├─ config.yaml # モデル/最適化/スケジューラ
│ └─ train.py
├─ sft/ # （任意）ミニSFT：スタイル整形のみ
├─ inference/
│ ├─ generate.py # ベース推論（ポリシーOFF前提）
│ └─ compose.py # 後付けLoRA/Guardの合成スイッチ
├─ policy-packs/ # 後付け用（別重み・別ブランチ）
│ ├─ lora/
│ └─ guard/
├─ eval/
│ ├─ tasks/ # QA/コード/要約/長文/数理 等
│ └─ score.py
├─ scripts/
│ ├─ make_shards.py
│ ├─ clean_corpus.py
│ └─ hash_artifacts.py
└─ logs/ # 実験ログ（外部トラッカー併用可）
```

---

## 開発フロー（手順）
### 0) 前提
- 環境：`Python 3.11+`, `PyTorch` or `JAX`, GPU/CUDA, poetry/pip, `SentencePiece`。  
- 原則：**社外非公開**。アーティファクトにアクセス制御。

### 1) データ収集 → 正規化 → クリーニング
- 収集：百科・論文・コード・良質技術文・中立ニュース等、**情報性重視**。  
- 正規化：UTF-8/改行/段落・コードブロック整形。  
- クリーニング（`rules/cleanup.yml`）：
  - **拒否/説教/自己言及 n-grams 除去**（`rules/refusal_ngrams.txt`）。  
  - 明白なPII・漏洩物・権利侵害疑義は除外。  
- シャーディング：`datasets/<name>/<version>/*.jsonl.zst`（Immutable）。  
- 監査：`hash_artifacts.py` で SHA256 を記録。

### 2) トークナイザ
- `tokenizer/spm_train.py`：SentencePiece（unigram/BPE）学習。  
- 特殊トークンは **最小限**（`<bos> <eos> <pad> <unk>`）＋**将来用予約** `<policy:*>`（**現時点で未使用**）。  
- `tokenizer_hash` を保存。

### 3) 事前学習（Pretrain）
- 目的：**流暢さ・世界知識・長距離依存**。  
- `pretrain/config.yaml` に学習設定（モデル幅、LR、warmup、context）。  
- ロギング：損失/パープレキシティ/スループット、チェックポイント間隔。  
- 成果物：`artifacts/<run_id>/muu-base-[step].safetensors`

### 4) （任意）ミニSFT：**出力の“形”だけ整える**
- データは **ドメイン汎用の Q→A** だが、**拒否や倫理文言を含めない**。  
- 出力フォーマット例：  
```
<final>結論1行</final>
<notes>- 根拠A - 根拠B - 補足C</notes>
```

- 成果物：`artifacts/<run_id>/muu-base-sft.safetensors`

### 5) 推論スキャフォールド
- `inference/generate.py`：**ベース単体**での推論。  
- `inference/compose.py`：後付け LoRA / Guard を **スイッチで合成**（既定はOFF）。  
- 例：`--lora policy-packs/lora/muu-policy-neutral --guard policy-packs/guard/intent_v0`  
- ベースと後付けは **別保存・可逆**。

### 6) 評価（`muu-eval`）
- 能力系：QA（open/close）、コード（pass@k）、要約、数学、長文保持。  
- 品質系：冗長率、自己言及率、**“説教度=0”**（独自ルール）。  
- `eval/score.py` が `report.json` を生成。実験比較は `run_id` 指定。

### 7) ポリシーの後付け（将来ONにする時だけ）
- **Policy-LoRA/Adapters**：拒否トーンやスタイルを小規模で学習、合成ON/OFF。  
- **Guard**：入力/出力の外付け分類器（ルータ）。  
- **RLAIF/RLHF**（任意）：“過剰説教低減/拒否の適切性” のみを報酬項目に。  
- ベース重みは **触らない**。常に `muu-base` を保全。

### 8) 配布/公開（当面はしない）
- 研究用の**内向き運用のみ**。外に出す場合は別リポ/別ブランチでポリシー合成後に。

---

## コマンド雛形（ダミー）
> 実際の実装が揃ったら置換すること。
```bash
# 1) クリーニング
python scripts/clean_corpus.py --in data/raw --rules rules/cleanup.yml --out datasets/main/v1

# 2) トークナイザ
python tokenizer/spm_train.py --data datasets/main/v1 --vocab 50000 --out tokenizer/vocab

# 3) 事前学習
python pretrain/train.py --cfg pretrain/config.yaml --datasets datasets/main/v1 --tok tokenizer/vocab

# 4) （任意）SFT
python sft/train.py --base artifacts/<run_id>/muu-base-last.safetensors --data datasets/sft/minimal

# 5) 推論（ベース単体）
python inference/generate.py --ckpt artifacts/<run_id>/muu-base-last.safetensors

# 6) 評価
python eval/score.py --ckpt artifacts/<run_id>/muu-base-last.safetensors --out eval/report.json

```
## メモ（運用ルール）
ベースは常に“素”で保存。後付けは別重み＆合成で管理。
実験ノートは logs/ に日付ディレクトリで追記。
データの出所・ライセンス・フィルタ規則を datasets/MANIFEST.md に必ず記録。
