from pydecisionutils import DecisionProblem, plot_regret_heatmap
import pandas as pd
import matplotlib.pyplot as plt


def main():
    payoff = pd.DataFrame(
        [
            [10, 5, -3],
            [7, 7, 7],
            [20, -10, -25],
        ],
        index=["A1", "A2", "A3"],
        columns=["s1", "s2", "s3"],
    )

    problem = DecisionProblem(payoff, name="Demo problem")

    print("WALD:")
    print(problem.wald().summary())
    print()

    print("MAXIMAX:")
    print(problem.maximax().summary())
    print()

    print("HURWICZ (alpha=0.6):")
    print(problem.hurwicz(alpha=0.6).summary())
    print()

    print("LAPLACE:")
    print(problem.laplace().summary())
    print()

    print("SAVAGE:")
    savage_result = problem.savage()
    print(savage_result.summary())
    
    regret = savage_result.extra["regret_matrix"]
    plot_regret_heatmap(regret, title="Regret heatmap (demo)")
    plt.show()


if __name__ == "__main__":
    main()
