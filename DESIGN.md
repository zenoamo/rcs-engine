# RCS Engine 設計メモ（Phase 5: Autonomous World Understanding）

## 現在のリポジトリ構造 / Phase 1〜4の実装状況

- `rcs/state.py` State Engine（Phase 1）
- `rcs/relation.py` Relation Engine（Phase 2）
- `rcs/transition.py` Transition Engine（Phase 3）
- `rcs/backward.py` Backward Reasoning Engine（Phase 4）
- `rcs/engine.py` RCSEngine ファサード（既存APIは維持）
- テスト: Phase 1〜4で32件

## 現在のアーキテクチャの問題点

- 知識の出所（観測/推論/予測/仮説/反実仮想）の統一管理がなかった
- 確率推定に平滑化がなく、少数観測で過信しやすかった
- 順方向と逆方向が別々に存在し、照合がなかった
- 概念発見が連鎖パターンのみだった

## 最終アーキテクチャ案と拡張計画

既存モジュールは変更せず、独立モジュールを追加して
ファサードに属性として接続する。

- `rcs/provenance.py` 知識の出所管理（5分類）
- `rcs/probabilistic.py` Dirichlet平滑化による確率推定
- `rcs/bidirectional.py` 双方向推論の照合
- `rcs/causal.py` 因果仮説候補（識別不能を明示、交絡候補、介入の区別）
- `rcs/concept.py` 概念候補（連鎖・分岐・合流・循環）
- `rcs/representation.py` 構造的特徴ベクトルと類似度
- `rcs/self_learning.py` 予測→観測→比較→学習ループと較正評価
- `rcs/counterfactual.py` 条件変更時の予測（反実仮想として区別）
- `rcs/language.py` 観測テキストの共起構造（外部知識を使わない）
- `rcs/research_loop.py` 自律研究ループと出所記録

## 実装順序 / 依存ライブラリ

出所管理→確率→双方向→因果→概念→表現→自己学習→反実仮想→
言語→研究ループの順に実装し、各段階で回帰テスト。
依存ライブラリなし（標準ライブラリのみ、CPUのみ）。
