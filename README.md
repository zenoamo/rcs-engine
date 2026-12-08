# RCS Engine

Relational Causal Space Engine — 観測から関係性を形成し、関係性から
構造を発見し、構造から推論できる基盤を目指す研究開発プロジェクト。

## Phase 1（現在）

- 観測データ（状態間の関係）を登録できる
- 状態を識別し、特徴量を持たせられる
- 関係を保存し、後から変更できる
- 目標状態から逆向きに関係経路を探索できる
- 経路の存在と因果関係の証明は明確に区別する（`causal_claim=False`）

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
