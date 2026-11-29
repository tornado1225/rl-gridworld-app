import numpy as np
import pandas as pd
import streamlit as st

from env import GridWorld
from q_learning import QLearningAgent


st.set_page_config(
    page_title="強化学習 GridWorld",
    page_icon="🤖",
    layout="wide",
)


ACTION_ARROWS = {
    0: "↑",
    1: "↓",
    2: "←",
    3: "→",
}


def create_grid_dataframe(
    env: GridWorld,
    path: list[tuple[int, int]] | None = None,
) -> pd.DataFrame:
    grid = np.full(
        (env.size, env.size),
        "",
        dtype=object,
    )

    for row, col in env.obstacles:
        grid[row, col] = "⬛"

    grid[env.start] = "🚀"
    grid[env.goal] = "🏆"

    if path:
        for index, position in enumerate(path):
            if position in env.obstacles:
                continue

            if position == env.start:
                continue

            if position == env.goal:
                continue

            grid[position] = f"{index}"

    return pd.DataFrame(
        grid,
        index=[f"行 {i}" for i in range(env.size)],
        columns=[f"列 {i}" for i in range(env.size)],
    )


def create_policy_dataframe(
    env: GridWorld,
    q_table: np.ndarray,
) -> pd.DataFrame:
    policy = np.full(
        (env.size, env.size),
        "",
        dtype=object,
    )

    for row in range(env.size):
        for col in range(env.size):
            position = (row, col)

            if position == env.start:
                policy[position] = "🚀"
                continue

            if position == env.goal:
                policy[position] = "🏆"
                continue

            if position in env.obstacles:
                policy[position] = "⬛"
                continue

            state = env.state_to_index(position)
            action = int(np.argmax(q_table[state]))

            policy[position] = ACTION_ARROWS[action]

    return pd.DataFrame(
        policy,
        index=[f"行 {i}" for i in range(env.size)],
        columns=[f"列 {i}" for i in range(env.size)],
    )


def q_table_to_dataframe(
    env: GridWorld,
    q_table: np.ndarray,
) -> pd.DataFrame:
    rows = []

    for state in range(env.state_count):
        row, col = env.index_to_state(state)

        rows.append(
            {
                "state": state,
                "row": row,
                "column": col,
                "up": q_table[state, 0],
                "down": q_table[state, 1],
                "left": q_table[state, 2],
                "right": q_table[state, 3],
                "max_q": np.max(q_table[state]),
                "best_action": env.ACTION_NAMES[
                    int(np.argmax(q_table[state]))
                ],
            }
        )

    return pd.DataFrame(rows)


st.title("🤖 強化学習 GridWorld")
st.write(
    "Q-learningエージェントが、障害物を避けて"
    "スタートからゴールまでの経路を学習します。"
)

with st.sidebar:
    st.header("環境設定")

    grid_size = st.slider(
        "グリッドサイズ",
        min_value=4,
        max_value=10,
        value=6,
    )

    max_obstacles = max(
        0,
        min(grid_size * grid_size // 3, 20),
    )

    obstacle_count = st.slider(
        "障害物数",
        min_value=0,
        max_value=max_obstacles,
        value=min(5, max_obstacles),
    )

    episodes = st.slider(
        "学習エピソード数",
        min_value=100,
        max_value=10000,
        value=2000,
        step=100,
    )

    st.header("Q-learning設定")

    learning_rate = st.slider(
        "学習率 α",
        min_value=0.01,
        max_value=1.0,
        value=0.1,
        step=0.01,
    )

    discount_factor = st.slider(
        "割引率 γ",
        min_value=0.0,
        max_value=0.999,
        value=0.95,
        step=0.01,
    )

    initial_epsilon = st.slider(
        "初期探索率 ε",
        min_value=0.0,
        max_value=1.0,
        value=1.0,
        step=0.05,
    )

    epsilon_decay = st.slider(
        "探索率減衰",
        min_value=0.90,
        max_value=0.9999,
        value=0.995,
        step=0.0005,
        format="%.4f",
    )

    seed = st.number_input(
        "乱数シード",
        min_value=0,
        max_value=999999,
        value=42,
    )

    train_button = st.button(
        "学習を開始",
        type="primary",
        use_container_width=True,
    )


if train_button:
    try:
        env = GridWorld(
            size=grid_size,
            obstacle_count=obstacle_count,
            step_penalty=-0.05,
            obstacle_penalty=-1.0,
            goal_reward=10.0,
            seed=int(seed),
        )

        agent = QLearningAgent(
            state_count=env.state_count,
            action_count=env.action_count,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon=initial_epsilon,
            epsilon_min=0.05,
            epsilon_decay=epsilon_decay,
            seed=int(seed),
        )

        with st.spinner("エージェントが学習しています..."):
            result = agent.train(
                env=env,
                episodes=episodes,
            )

            path, path_reward, reached_goal = (
                agent.get_greedy_path(env)
            )

        st.session_state["env"] = env
        st.session_state["agent"] = agent
        st.session_state["result"] = result
        st.session_state["path"] = path
        st.session_state["path_reward"] = path_reward
        st.session_state["reached_goal"] = reached_goal

    except Exception as error:
        st.error(f"学習中にエラーが発生しました: {error}")


if "result" not in st.session_state:
    st.info(
        "左側の設定を調整し、「学習を開始」を押してください。"
    )
    st.stop()


env = st.session_state["env"]
result = st.session_state["result"]
path = st.session_state["path"]
path_reward = st.session_state["path_reward"]
reached_goal = st.session_state["reached_goal"]

recent_window = min(100, len(result.success_history))

recent_success_rate = (
    np.mean(result.success_history[-recent_window:]) * 100
)

average_reward = float(np.mean(result.rewards))
best_reward = float(np.max(result.rewards))

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "直近の成功率",
    f"{recent_success_rate:.1f}%",
)

metric2.metric(
    "平均報酬",
    f"{average_reward:.2f}",
)

metric3.metric(
    "最高報酬",
    f"{best_reward:.2f}",
)

metric4.metric(
    "最終探索率",
    f"{result.epsilon_history[-1]:.3f}",
)

if reached_goal:
    st.success(
        f"学習済みエージェントは"
        f"{len(path) - 1}ステップでゴールしました。"
    )
else:
    st.warning(
        "学習済み経路ではゴールに到達できませんでした。"
        "エピソード数を増やして再学習してください。"
    )

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "学習結果",
        "経路",
        "方策",
        "Qテーブル",
    ]
)

with tab1:
    history_df = pd.DataFrame(
        {
            "episode": np.arange(
                1,
                len(result.rewards) + 1,
            ),
            "reward": result.rewards,
            "success": result.success_history,
            "epsilon": result.epsilon_history,
        }
    )

    rolling_window = min(100, len(history_df))

    history_df["移動平均報酬"] = (
        history_df["reward"]
        .rolling(rolling_window, min_periods=1)
        .mean()
    )

    history_df["移動成功率"] = (
        history_df["success"]
        .rolling(rolling_window, min_periods=1)
        .mean()
        * 100
    )

    st.subheader("報酬の推移")
    st.line_chart(
        history_df.set_index("episode")[
            ["reward", "移動平均報酬"]
        ]
    )

    st.subheader("成功率の推移")
    st.line_chart(
        history_df.set_index("episode")[
            ["移動成功率"]
        ]
    )

with tab2:
    st.subheader("学習した経路")

    st.dataframe(
        create_grid_dataframe(env, path),
        use_container_width=True,
    )

    st.write(f"経路報酬: `{path_reward:.2f}`")
    st.write(f"ステップ数: `{len(path) - 1}`")

    st.caption(
        "🚀: スタート / 🏆: ゴール / ⬛: 障害物 / "
        "数値: 経路の順番"
    )

with tab3:
    st.subheader("学習済み方策")

    st.dataframe(
        create_policy_dataframe(
            env,
            result.q_table,
        ),
        use_container_width=True,
    )

    st.caption(
        "各マスの矢印は、その状態でQ値が最大となる行動です。"
    )

with tab4:
    q_table_df = q_table_to_dataframe(
        env,
        result.q_table,
    )

    st.subheader("Qテーブル")

    st.dataframe(
        q_table_df.style.format(
            {
                "up": "{:.3f}",
                "down": "{:.3f}",
                "left": "{:.3f}",
                "right": "{:.3f}",
                "max_q": "{:.3f}",
            }
        ),
        use_container_width=True,
    )

    csv_data = q_table_df.to_csv(
        index=False,
    ).encode("utf-8-sig")

    st.download_button(
        label="QテーブルをCSVでダウンロード",
        data=csv_data,
        file_name="q_table.csv",
        mime="text/csv",
    )
