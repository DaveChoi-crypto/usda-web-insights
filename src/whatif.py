"""
Precompute the what-if grid for the app's engagement simulator.

The simulator uses the weighted logistic regression (page, device, US vs non-US,
returning-user share, weekend, plus the page x mobile interaction), refit on all
genuine traffic of the four modeled pages. We chose it over the tuned Random
Forest for this view because its answers change smoothly when one setting moves;
the deep Random Forest is more accurate on segments but jumps between nearby
settings, which is confusing in a slider tool. The Random Forest still scores
the profile likelihoods.

Grid: page x device x US/non-US x returning-user share (0-60% in 5-point steps) x
weekend. "support" = genuine sessions in the data for that page, device and
location, so the app can warn about rare combinations.

Output: data/whatif_grid.csv
"""
import itertools
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import GROUPS, PAGES, fit_glm, prepare  # noqa: E402


def main(model_csv, out_dir):
    raw = pd.read_csv(model_csv, parse_dates=["date"])
    gen = prepare(raw)
    gen = gen[gen.bot_flag == 0]
    glm = fit_glm(gen, [t for k, t in GROUPS.items() if k != "Month"] + ["C(page):mobile"])
    grid = pd.DataFrame(list(itertools.product(
        PAGES, ["desktop", "mobile", "tablet/other"], [1, 0],
        [round(r * 0.05, 2) for r in range(13)], [0, 1])),
        columns=["page", "device", "is_us", "returning_share", "weekend"])
    grid["ret_10"] = grid.returning_share * 10
    grid["mobile"] = (grid.device == "mobile").astype(int)
    grid["probability"] = glm.predict(grid).values
    sup = gen.groupby(["page", "device", "is_us"]).sessions.sum().rename("support")
    grid = grid.join(sup, on=["page", "device", "is_us"]).fillna({"support": 0})
    grid.drop(columns=["ret_10", "mobile"]).to_csv(f"{out_dir}/whatif_grid.csv", index=False)
    x = grid[(grid.page == "Homepage") & (grid.device == "mobile") & (grid.is_us == 1) & (grid.weekend == 0)]
    print(x[["returning_share", "probability"]].round(3).T.to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
