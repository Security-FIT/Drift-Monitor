from scipy.stats import norm
from sklearn.metrics import det_curve, DetCurveDisplay
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve

def calculate_EER(name, labels, scores, plot_det: bool, det_subtitle: str) -> float:
        """
        Calculate the Equal Error Rate (EER) from the labels and scores
        """
        # inv_scores = [1 - s for s in scores]

        # print(f"Labels: {labels}")
        # print(f"Scores: {scores}")
        # fpr, fnr, _ = det_curve(labels, scores, pos_label=0)

        # print(f"fpr: {fpr}, fnr: {fnr}")

    
        # fpr, tpr, _ = roc_curve(labels, scores, pos_label=0)
        # fnr = 1 - tpr
        # eer = fpr[np.nanargmin(np.abs(fnr - fpr))]
        # print(f"EER: {eer}")

        fpr, fnr, _ = det_curve(labels, scores, pos_label=0)

        # eer from fpr and fnr can differ a bit (its an approximation), so we compute both and take the average
        eer_fpr = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        eer_fnr = fnr[np.nanargmin(np.absolute((fnr - fpr)))]
        eer = (eer_fpr + eer_fnr) / 2

        # Display the DET curve
        if plot_det:
            # eer_fpr_probit = norm.ppf(eer_fpr)
            # eer_fnr_probit = norm.ppf(eer_fnr)
            eer_probit = norm.ppf(eer)

            DetCurveDisplay(fpr=fpr, fnr=fnr, pos_label=0).plot()
            # plt.plot(
            #     eer_fpr_probit,
            #     eer_fpr_probit,
            #     marker="o",
            #     markersize=5,
            #     label=f"EER from FPR: {eer:.2f}",
            #     color="blue",
            # )
            # plt.plot(
            #     eer_fnr_probit,
            #     eer_fnr_probit,
            #     marker="o",
            #     markersize=5,
            #     label=f"EER from FNR: {eer:.2f}",
            #     color="green",
            # )
            plt.plot(eer_probit, eer_probit, marker="o", markersize=4, label=f"EER: {eer:.2f}", color="red")
            plt.legend()
            plt.title(f"DET Curve {name} {det_subtitle}")
            plt.savefig(f"./{name}_{det_subtitle}_DET.png")

        return eer
