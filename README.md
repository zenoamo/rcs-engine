# RCS Engine

Relational Causal Space Engine — 観測から関係性を形成し、関係性から
構造を発見し、構造から推論できる基盤を目指す研究開発プロジェクト。

## Phase 1

- 観測データ（状態間の関係）を登録できる
- 状態を識別し、特徴量を持たせられる
- 関係を保存し、後から変更できる
- 目標状態から逆向きに関係経路を探索できる
- 経路の存在と因果関係の証明は明確に区別する（`causal_claim=False`）

## Phase 2

- 関係に観測元・登録日時・推論由来かどうかを持たせられる
- 未知の関係種別も文字列として登録できる
- `find_path()` / `find_all_paths()` で関係の連鎖を探索できる
- `get_neighbors()` で隣接状態を取得できる
- `detect_common_patterns()` で、互いに重ならない複数の例に共通する
  連鎖構造を、意味を与えずに構造として抽出できる

## Phase 3

- 状態遷移を関係性とは独立に記録できる（関係がある≠遷移がある）
- 同じ条件での繰り返し観測を集計し、遷移先の分布を計算できる
- `predict_next()` は候補・推定確率・根拠の観測数・不確実性を返し、
  観測がなければ予測不能を返す。予測と観測事実は区別される

依存ライブラリなし。Python 3.10+ / CPUのみで動作。

## 実行

```bash
python -m examples.phase1_backward
python -m unittest discover -s tests -v
```

## ロードマップ

Phase 1 状態と観測 / Phase 2 関係の連鎖 / Phase 3 共通構造の抽出 /
Phase 4 順方向遷移 / Phase 5 逆方向探索 / Phase 6 確率的推論 /
Phase 7 因果モデルと反実仮想 / Phase 8 概念の抽象化 /
Phase 9 自然言語・多言語入力

## Phase 4

- 目標状態から観測済み遷移を逆向きに探索し、前状態・経路の候補集合を返す
- 最大深度・最大候補数・条件・最小信頼度・観測済みのみ、で絞り込める
- 経路スコアは順位付け用で、逆方向の確率ではない（事前分布なしに断定しない）
- Phase 1の関係ベース `solve_backward()` は既定のまま維持

## Phase 5（現在）: Autonomous World Understanding

設計の詳細は `DESIGN.md`。追加モジュール:
出所管理（観測/推論/予測/仮説/反実仮想）、確率推定（平滑化）、
双方向推論、因果仮説候補、概念発見、構造的表現、自己学習ループ、
反実仮想、言語インターフェース、自律研究ループ。
因果は仮説としてのみ扱い、識別不能なものは識別不能と明示する。

## Phase 6-9（現在）

確率推論（経験確率と事後確率の区別、不確実性の種類、複数ステップ、
事前分布なしでは逆確率を断定しない）、因果仮説（反証・代替説明・
SCM・介入予測の区別）、概念発見（潜在概念、未知データへの適用と
修正、品質評価）、自己学習（予測追跡、誤差分析、仮説状態、
モデルバージョン、観測候補提案）を統合。詳細は既存モジュールの拡張。

## AG News experiment (optional)

`experiments/ag_news_experiment.py` loads AG News (`SetFit/ag_news`)
with Hugging Face Datasets (`pip install -r
requirements-experiments.txt`), adapts rows to RCS observations,
enforces train/validation/test separation with exact-text overlap
checks, and compares majority / frequency / RCS-without-concepts /
full-RCS baselines. Results, predictions and the model are saved to
`experiments/results/ag_news/`. The core engine remains
dependency-free; the dataset itself is not redistributed here.

## 構造蒸留（Structural Distillation）

`rcs/structural_distillation.py` は、LLMの回答と根拠資料を
（主語・関係・目的語）＋極性・様相・数量詞・数値の主張グラフへ
蒸留し、決定的なグラフ比較で監査するハルシネーション監査器。

- 判定: supported / contradicted（否定反転・数値不一致・方向入替）/
  unsupported / overgeneralized（一部→すべて）/
  certainty_inflation（可能性→断定）/ causal_overclaim（相関→因果）
- 「完全」の意味は限定付き: 回答の全文が、監査された主張か
  「検証不能」として明示フラグされた文のどちらかになる。
  蒸留できなかった文は黙って通過せず、監査は不合格になる
- 世界そのものとの照合ではなく、与えられた根拠との照合である。
  蒸留器（LLM等）が構造化主張を直接渡す `audit_claims()` もある

```bash
python -m examples.structural_distillation
```

## ほぼゼロ知識学習（Almost-Zero-Knowledge Learning）

`rcs/almost_zero_knowledge.py` は、AegisProof-miniのゼロ知識学習の
RCS版。学習対象は重みではなく構造（観測を支配する関係パターン）で、
公開出力はデータのコミットメント、概念のコミットメント、
「保留データでの支持が閾値以上か」の1ビットだけ。正確な数・精度・
概念名・観測は公開されない。カウントは秘密分散され、単独のシェア
からは復元できない。

「ほぼ」は意図的で、漏洩予算を明示している。シェアを結合する段は
MPC/ZKPバックエンドのシミュレーションであり、実秘匿を主張するには
その段の置換が必要。

```bash
python -m examples.almost_zero_knowledge
```
