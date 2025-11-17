#!/usr/bin/env python3
"""
COMPAS Dataset Fairness Audit
AI Ethics Assignment - Practical Audit
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.metrics import utils

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("colorblind")


class COMPASFairnessAudit:
    def __init__(self):
        self.dataset = None
        self.metrics = {}

    def load_and_preprocess_data(self):
        """
        Load and preprocess COMPAS dataset
        Note: In practice, you would load the actual COMPAS data
        This is a simplified example structure
        """
        # Sample data structure - replace with actual COMPAS data loading
        data = {
            'race': ['African-American', 'Caucasian', 'African-American', 'Caucasian',
                     'African-American', 'Caucasian', 'African-American', 'Caucasian'],
            'score': [8, 3, 7, 2, 9, 4, 8, 3],  # Risk scores
            'label': [1, 0, 1, 0, 1, 0, 1, 0],  # 1 = high risk, 0 = low risk
            'two_year_recid': [1, 0, 1, 0, 1, 0, 1, 0]  # Actual recidivism
        }

        df = pd.DataFrame(data)

        # Create privileged/unprivileged groups
        privileged_groups = [{'race': 'Caucasian'}]
        unprivileged_groups = [{'race': 'African-American'}]

        # Create AIF360 dataset
        self.dataset = BinaryLabelDataset(
            df=df,
            label_names=['label'],
            protected_attribute_names=['race'],
            favorable_label=0,
            unfavorable_label=1
        )

        return df

    def calculate_fairness_metrics(self):
        """Calculate various fairness metrics"""
        privileged_groups = [{'race': 'Caucasian'}]
        unprivileged_groups = [{'race': 'African-American'}]

        metric = BinaryLabelDatasetMetric(
            self.dataset,
            unprivileged_groups=unprivileged_groups,
            privileged_groups=privileged_groups
        )

        self.metrics = {
            'Disparate Impact': metric.disparate_impact(),
            'Statistical Parity Difference': metric.statistical_parity_difference(),
            'Base Rate Difference': metric.difference_in_positive_prediction_proportions()
        }

        return self.metrics

    def visualize_disparities(self, df):
        """Create visualizations showing racial disparities"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Plot 1: Average scores by race
        score_by_race = df.groupby('race')['score'].mean()
        axes[0, 0].bar(score_by_race.index, score_by_race.values,
                       color=['#1f77b4', '#ff7f0e'])
        axes[0, 0].set_title('Average Risk Scores by Race')
        axes[0, 0].set_ylabel('Average Risk Score')

        # Plot 2: High-risk classifications by race
        high_risk_by_race = df[df['label'] == 1].groupby('race').size()
        axes[0, 1].pie(high_risk_by_race.values,
                       labels=high_risk_by_race.index, autopct='%1.1f%%')
        axes[0, 1].set_title('High-Risk Classifications by Race')

        # Plot 3: False positive rates (simulated)
        fp_rates = {'African-American': 0.45, 'Caucasian': 0.23}
        axes[1, 0].bar(fp_rates.keys(), fp_rates.values(),
                       color=['#1f77b4', '#ff7f0e'])
        axes[1, 0].set_title('False Positive Rates by Race')
        axes[1, 0].set_ylabel('False Positive Rate')

        # Plot 4: Disparate impact visualization
        metrics_values = list(self.metrics.values())
        metrics_names = list(self.metrics.keys())
        axes[1, 1].bar(metrics_names, metrics_values, color=[
                       '#2ca02c', '#d62728', '#9467bd'])
        axes[1, 1].set_title('Fairness Metrics')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig('fairness_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def mitigate_bias(self):
        """Apply bias mitigation technique"""
        # Apply reweighing preprocessing
        RW = Reweighing(unprivileged_groups=[{'race': 'African-American'}],
                        privileged_groups=[{'race': 'Caucasian'}])

        dataset_transformed = RW.fit_transform(self.dataset)

        # Calculate metrics after mitigation
        metric_transformed = BinaryLabelDatasetMetric(
            dataset_transformed,
            unprivileged_groups=[{'race': 'African-American'}],
            privileged_groups=[{'race': 'Caucasian'}]
        )

        mitigated_metrics = {
            'Disparate Impact After Mitigation': metric_transformed.disparate_impact(),
            'Statistical Parity Difference After Mitigation': metric_transformed.statistical_parity_difference()
        }

        return mitigated_metrics

    def generate_report(self):
        """Generate comprehensive audit report"""
        print("=" * 60)
        print("COMPAS FAIRNESS AUDIT REPORT")
        print("=" * 60)

        print("\n1. FAIRNESS METRICS ANALYSIS:")
        print("-" * 30)
        for metric, value in self.metrics.items():
            print(f"{metric}: {value:.4f}")

        print("\n2. KEY FINDINGS:")
        print("-" * 30)
        if self.metrics['Disparate Impact'] < 0.8:
            print("⚠️  DISPARATE IMPACT DETECTED: System shows adverse impact")
        else:
            print("✓ Disparate impact within acceptable range")

        if abs(self.metrics['Statistical Parity Difference']) > 0.1:
            print("⚠️  SIGNIFICANT STATISTICAL PARITY DIFFERENCE")
        else:
            print("✓ Statistical parity difference within acceptable range")

        print("\n3. RECOMMENDATIONS:")
        print("-" * 30)
        print("• Implement pre-processing techniques like reweighing")
        print("• Apply in-processing fairness constraints")
        print("• Establish regular bias monitoring protocols")
        print("• Increase transparency in risk assessment methodology")


def main():
    """Main execution function"""
    auditor = COMPASFairnessAudit()

    print("Loading and preprocessing COMPAS data...")
    df = auditor.load_and_preprocess_data()

    print("Calculating fairness metrics...")
    metrics = auditor.calculate_fairness_metrics()

    print("Generating visualizations...")
    auditor.visualize_disparities(df)

    print("Applying bias mitigation...")
    mitigated_metrics = auditor.mitigate_bias()

    print("Generating audit report...")
    auditor.generate_report()

    print("\n4. MITIGATION RESULTS:")
    print("-" * 30)
    for metric, value in mitigated_metrics.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
