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

## Phase 3（現在）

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
