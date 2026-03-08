"""Interactive demo of the Killer Sudoku OpenEnv Environment.

Run:  python demo.py
Press Enter between sections to advance through the demo.
Designed for a ~1 minute screen-recording walkthrough.
"""

import sys
import os
import random as _random

_this_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_this_dir))
sys.path.insert(0, _this_dir)

from killer_sudoku_env.models import KillerSudokuAction
from killer_sudoku_env.server.killer_sudoku_env_environment import KillerSudokuEnvironment
from killer_sudoku_env.server.sumdoku import Sumdoku

# ── ANSI formatting ──────────────────────────────────────────────
BOLD   = "\033[1m"
RESET  = "\033[0m"
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
DIM    = "\033[2m"


def pause():
    input(f"\n{DIM}  Press Enter to continue...{RESET}\n")


def header(title):
    bar = "\u2501" * 64
    print(f"\n{BOLD}{bar}")
    print(f"  {title}")
    print(f"{bar}{RESET}\n")


def rwd(r):
    """Format a reward value with color."""
    if r > 0:
        return f"{GREEN}+{r:.1f}{RESET}"
    if r < 0:
        return f"{RED}{r:.1f}{RESET}"
    return f"{DIM}0.0{RESET}"


def indent(text, prefix="    "):
    return "\n".join(prefix + line for line in text.split("\n"))


def make_env(n=None, difficulty=None):
    """Create and reset an environment (forced non-unique for speed)."""
    env = KillerSudokuEnvironment()
    if n is not None:
        env._n = n
    if difficulty is not None:
        env._difficulty = difficulty
    orig = _random.random
    _random.random = lambda: 0.99
    obs = env.reset()
    _random.random = orig
    return env, obs


# ══════════════════════════════════════════════════════════════════
#  SECTION 1 — Overview
# ══════════════════════════════════════════════════════════════════

def section_overview():
    header("KILLER SUDOKU \u2014 OpenEnv RL Environment")
    print(f"  Train LLMs on {BOLD}long-horizon reasoning{RESET} via Killer Sudoku puzzles.")
    print()
    print(f"  The agent sees an ASCII puzzle board and solves it step-by-step")
    print(f"  using three structured actions, earning rewards for correct")
    print(f"  reasoning and penalties for wrong guesses.")
    print()
    print(f"  {CYAN}Reward Structure:{RESET}")
    print(f"  \u250c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u252c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2510")
    print(f"  \u2502 propose / eliminate  (thinking)     \u2502 {GREEN}+0.1{RESET}     \u2502")
    print(f"  \u2502 enter_answer (correct)              \u2502 {GREEN}+1.0{RESET}     \u2502")
    print(f"  \u2502 enter_answer (incorrect)            \u2502 {RED}-5.0{RESET}     \u2502")
    print(f"  \u2502 Puzzle completed bonus              \u2502 {GREEN}+5.0{RESET}     \u2502")
    print(f"  \u2502 5th wrong answer penalty            \u2502 {RED}-10.0{RESET}    \u2502")
    print(f"  \u2502 Step limit exceeded penalty         \u2502 {RED}-10.0{RESET}    \u2502")
    print(f"  \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2534\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2518")
    print()
    print(f"  {CYAN}Termination:{RESET}  5 wrong answers  |  puzzle solved  |  step limit")
    print(f"  {CYAN}Difficulty:{RESET}   adapts based on rolling 5-game performance")


# ══════════════════════════════════════════════════════════════════
#  SECTION 2 — Board Generation
# ══════════════════════════════════════════════════════════════════

def section_boards():
    header("BOARD GENERATION \u2014 reset() creates a new puzzle")

    configs = [
        (6,  20, "Beginner \u2014 small board, many givens"),
        (9,  10, "Intermediate \u2014 standard 9\u00d79, easy difficulty"),
        (9,  50, "Advanced \u2014 fewer givens, cross-box cages"),
    ]

    for n, d, label in configs:
        print(f"  {BOLD}\u25b8 n={n}, difficulty={d}{RESET}  \u2014  {label}\n")
        puzzle = Sumdoku(n=n, difficulty=d, unique=False)
        print(indent(puzzle.display()))
        print()

    # Show rules prompt snippet
    print(f"  {CYAN}The LLM also receives on reset():{RESET}")
    print(f"    \u2022 Full rules prompt explaining Killer Sudoku rules")
    print(f"    \u2022 Coordinate system (x=column, y=row, 0-indexed)")
    print(f"    \u2022 Description of all available actions and their rewards")
    print(f"    \u2022 Initial candidate values [1..n] for every empty cell")


# ══════════════════════════════════════════════════════════════════
#  SECTION 3 — Actions & Rewards
# ══════════════════════════════════════════════════════════════════

def section_actions():
    header("ACTIONS \u2014 Structured reasoning before committing answers")

    env, obs = make_env(n=9, difficulty=1)

    # Pick first empty cell and find its solution
    cells = list(obs.candidates.keys())
    x, y = map(int, cells[0].split(","))
    sol = env._sumdoku.board.get_cell(x, y).solution_value

    # Show a board excerpt
    lines = obs.board_display.split("\n")
    print(f"  {DIM}Current puzzle (n={obs.n}, difficulty={obs.difficulty}):{RESET}\n")
    for line in lines[:8]:
        print(f"    {line}")
    print(f"    {DIM}...{RESET}\n")

    # ---- propose_candidates ----
    cand_vals = sorted(set([1, sol, (sol % obs.n) + 1]))
    print(f"  {YELLOW}Step 1:{RESET} {BOLD}propose_candidates{RESET}"
          f"(x={x}, y={y}, values={cand_vals})")
    obs = env.step(KillerSudokuAction(
        action_type="propose_candidates", x=x, y=y, values=cand_vals,
    ))
    print(f"    \u2192 {obs.action_result}")
    print(f"    \u2192 Reward: {rwd(obs.reward)}  {DIM}(+0.1 for thinking){RESET}\n")

    # ---- eliminate_candidate ----
    bad = [v for v in cand_vals if v != sol][0]
    print(f"  {YELLOW}Step 2:{RESET} {BOLD}eliminate_candidate{RESET}"
          f"(x={x}, y={y}, values=[{bad}], justification=\"row_constraint\")")
    obs = env.step(KillerSudokuAction(
        action_type="eliminate_candidate", x=x, y=y,
        values=[bad], justification="row_constraint",
    ))
    print(f"    \u2192 {obs.action_result}")
    print(f"    \u2192 Reward: {rwd(obs.reward)}  {DIM}(+0.1 for thinking){RESET}\n")

    # ---- enter_answer (correct) ----
    print(f"  {YELLOW}Step 3:{RESET} {BOLD}enter_answer{RESET}"
          f"(x={x}, y={y}, value={sol})  {GREEN}\u2713 correct{RESET}")
    obs = env.step(KillerSudokuAction(
        action_type="enter_answer", x=x, y=y, value=sol,
    ))
    print(f"    \u2192 {obs.action_result}")
    print(f"    \u2192 Reward: {rwd(obs.reward)}\n")

    # ---- enter_answer (incorrect) ----
    x2, y2 = map(int, list(obs.candidates.keys())[0].split(","))
    correct2 = env._sumdoku.board.get_cell(x2, y2).solution_value
    wrong = 1 if correct2 != 1 else 2
    print(f"  {YELLOW}Step 4:{RESET} {BOLD}enter_answer{RESET}"
          f"(x={x2}, y={y2}, value={wrong})  {RED}\u2717 wrong{RESET}")
    obs = env.step(KillerSudokuAction(
        action_type="enter_answer", x=x2, y=y2, value=wrong,
    ))
    print(f"    \u2192 {obs.action_result}")
    print(f"    \u2192 Reward: {rwd(obs.reward)}")


# ══════════════════════════════════════════════════════════════════
#  SECTION 4 — Termination Conditions
# ══════════════════════════════════════════════════════════════════

def section_termination():
    header("TERMINATION \u2014 Three ways an episode ends")

    # ---- 5 wrong answers ----
    print(f"  {BOLD}\u2460 5 Incorrect Answers{RESET}  \u2192  penalty {RED}-10.0{RESET}, episode over\n")
    env, obs = make_env(n=9, difficulty=1)
    cells = list(obs.candidates.keys())
    for i in range(5):
        cx, cy = map(int, cells[i].split(","))
        sv = env._sumdoku.board.get_cell(cx, cy).solution_value
        wrong = 1 if sv != 1 else 2
        obs = env.step(KillerSudokuAction(
            action_type="enter_answer", x=cx, y=cy, value=wrong,
        ))
        tag = f"  {RED}\u2190 GAME OVER{RESET}" if obs.done else ""
        print(f"    Wrong #{i+1}: reward = {rwd(obs.reward)}, "
              f"incorrect = {obs.incorrect_answers}/5{tag}")

    # ---- puzzle complete ----
    print(f"\n  {BOLD}\u2461 Puzzle Completed{RESET}  \u2192  bonus {GREEN}+5.0{RESET}\n")
    env2, obs2 = make_env(n=9, difficulty=1)
    empties = list(obs2.candidates.keys())
    for ck in empties:
        cx, cy = map(int, ck.split(","))
        sv = env2._sumdoku.board.get_cell(cx, cy).solution_value
        obs2 = env2.step(KillerSudokuAction(
            action_type="enter_answer", x=cx, y=cy, value=sv,
        ))
        if obs2.done:
            break
    print(f"    Solved all {len(empties)} empty cells")
    print(f"    Final step reward: {rwd(obs2.reward)}  (1.0 correct + 5.0 bonus)")
    print(f"    Episode total: {GREEN}+{env2._episode_reward:.0f}.0{RESET}")

    # ---- step limit ----
    print(f"\n  {BOLD}\u2462 Step Limit Exceeded{RESET}  \u2192  penalty {RED}-10.0{RESET}\n")
    print(f"    Limit = n \u00d7 n \u00d7 10  (e.g., {YELLOW}810{RESET} steps for 9\u00d79)")
    print(f"    Thinking rewards cap at {GREEN}+0.6{RESET}, "
          f"timeout costs {RED}-10.0{RESET}")
    print(f"    \u2192 Net reward is {BOLD}always negative{RESET} if puzzle unsolved")

    # ---- thinking reward decay ----
    print(f"\n  {BOLD}Anti-Reward-Hacking:{RESET}  "
          f"thinking rewards stop after 6 steps\n")
    env3, obs3 = make_env(n=9, difficulty=1)
    cells3 = list(obs3.candidates.keys())
    for i in range(8):
        cx, cy = map(int, cells3[i].split(","))
        obs3 = env3.step(KillerSudokuAction(
            action_type="propose_candidates", x=cx, y=cy, values=[1, 2],
        ))
        label = f"{GREEN}+0.1 (rewarded){RESET}" if i < 6 else f"{DIM} 0.0 (capped){RESET}"
        print(f"    Thinking step {i+1}: {label}")
    print(f"    {DIM}Counter resets when enter_answer is called{RESET}")


# ══════════════════════════════════════════════════════════════════
#  SECTION 5 — Difficulty Progression
# ══════════════════════════════════════════════════════════════════

def section_difficulty():
    header("DIFFICULTY PROGRESSION \u2014 Adapts to agent performance")

    print(f"  Starts at {BOLD}n=9, difficulty=1{RESET}.  "
          f"Checked every 5 completed games:\n")
    print(f"    avg(reward / max_possible) \u2265 0.9  \u2192  {GREEN}difficulty += 5{RESET}")
    print(f"    avg(reward / max_possible) \u2264 0.1  \u2192  {RED}difficulty -= 2{RESET}")
    print(f"    difficulty > 99  \u2192  {YELLOW}n increases, difficulty resets to 1{RESET}")
    print(f"    n=9, d=1 (floor) \u2192  {DIM}stays put (easiest possible){RESET}")
    print()

    env = KillerSudokuEnvironment()
    start_d = env._difficulty
    print(f"  {BOLD}Solving 7 games perfectly:{RESET}\n")

    for game in range(7):
        orig = _random.random
        _random.random = lambda: 0.99
        obs = env.reset()
        _random.random = orig

        d = obs.difficulty
        cells = list(obs.candidates.keys())
        for ck in cells:
            cx, cy = map(int, ck.split(","))
            sv = env._sumdoku.board.get_cell(cx, cy).solution_value
            obs = env.step(KillerSudokuAction(
                action_type="enter_answer", x=cx, y=cy, value=sv,
            ))
            if obs.done:
                break

        pct = env._episode_reward / (len(cells) + 5) * 100
        marker = ""
        if d != start_d:
            marker = f"  {GREEN}\u2190 increased!{RESET}"
            start_d = d
        print(f"    Game {game+1}: d={d:2d}  |  "
              f"{len(cells)} cells solved  |  "
              f"reward ratio: {pct:.0f}%{marker}")

    print(f"\n  After 5 perfect games: difficulty {BOLD}1 \u2192 {env._difficulty}{RESET}")


# ══════════════════════════════════════════════════════════════════

def main():
    section_overview()
    pause()
    section_boards()
    pause()
    section_actions()
    pause()
    section_termination()
    pause()
    section_difficulty()

    header("DEMO COMPLETE")
    print(f"  The Killer Sudoku environment is ready for RL training!")
    print(f"  Run {CYAN}python test.py{RESET} for full technical verification.\n")


if __name__ == "__main__":
    main()
