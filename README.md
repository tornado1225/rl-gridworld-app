# Reinforcement Learning GridWorld

Q-learningを使って、エージェントが障害物を避けながら
ゴールまでの経路を学習するStreamlitアプリです。

## 主な機能

- GridWorld環境の自動生成
- Q-learningによる方策学習
- ε-greedyによる探索
- 報酬履歴のグラフ表示
- 成功率の表示
- 学習経路の可視化
- Qテーブルの表示
- QテーブルのCSVダウンロード

## アルゴリズム

Q-learningでは、次の式を使ってQ値を更新します。

```text
Q(s, a) ← Q(s, a)
          + α × [r + γ max Q(s', a') - Q(s, a)]
```

- `s`: 現在の状態
- `a`: 選択した行動
- `r`: 得られた報酬
- `s'`: 次の状態
- `α`: 学習率
- `γ`: 割引率

## ローカル実行

### 1. リポジトリをクローン

```bash
git clone https://github.com/YOUR_NAME/rl-gridworld-app.git
cd rl-gridworld-app
```

### 2. 仮想環境を作成

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. ライブラリをインストール

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. アプリを起動

```bash
streamlit run app.py
```

## ディレクトリ構成

```text
rl-gridworld-app/
├── app.py
├── env.py
├── q_learning.py
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    └── config.toml
```

## 今後の拡張案

- SARSAの追加
- Q-learningとSARSAの比較
- Stable-Baselines3への対応
- DQNへの変更
- 迷路編集機能
- 学習モデルの保存と読み込み
- 複数エージェントへの対応
- AI企業経営環境への変更

## ライセンス

MIT License
