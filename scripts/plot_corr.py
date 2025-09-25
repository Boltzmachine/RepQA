import json
import pandas as pd
import matplotlib.pyplot as plt



def main():
    path = "results/Qwen-Qwen2.5-7B-Instruct_TGRPO.json"
    results = json.load(open(path))
    for key, value in results.items():
        metrics = results[key].pop('metrics')
        results[key] = value | metrics
    df = pd.DataFrame.from_dict(results, 'index')
    df['acc'] = df['acc'].apply(lambda x: 'r' if x else 'b')
    # df.plot.scatter(x='pls', y='grade', c='acc')
    df.plot.scatter(x='pls', y='grade')
    plt.savefig("figures/qwen.png")


if __name__ == "__main__":
    main()


