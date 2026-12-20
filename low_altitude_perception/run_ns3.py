"""
NS-3 Data-Driven Low-Altitude Wireless Environment Perception Prototype

Pipeline:
  1. Load NS-3 MANET simulation data from preparation
  2. Enhance to 4 scenarios x 3 bands training dataset
  3. Train environment state classifier
  4. Generate radio environment map
  5. Output visualizations
"""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def check_deps():
    missing = []
    for pkg in ['torch', 'sklearn', 'scipy', 'matplotlib', 'pandas']:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    return missing


def run():
    import numpy as np
    import torch
    from ns3_data_enhancer import NS3DataEnhancer
    from env_classifier import EnvironmentStateClassifier
    from radio_environment_map import RadioEnvironmentMap
    from visualization import Visualizer
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)

    PREP_DIR = r"E:\桌面\preparation\MANET组网实验-面向AI训练的低空MANET射频数据集生成与特性分析\results"
    OUTPUT_DIR = './results_ns3'
    DATA_DIR = './data_ns3'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 70)
    print("  AI-Based Low-Altitude Wireless Environment Perception")
    print("  NS-3 Physical Simulation Data-Driven Version")
    print("=" * 70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n[Info] Device: {device}")

    # === Stage 1: Data Enhancement ===
    print("\n" + "-" * 70)
    print("[Stage 1/5] Loading NS-3 data and enhancing")
    print("-" * 70)
    t0 = time.time()

    enhancer = NS3DataEnhancer(PREP_DIR, random_seed=42)
    dataset = enhancer.generate_dataset(output_dir=DATA_DIR, train_ratio=0.8, max_rows=None)

    t1 = time.time()
    print(f"  Data gen time: {t1-t0:.1f}s")
    train_samples = dataset['train']
    test_samples = dataset['test']
    print(f"  Train: {len(train_samples)}, Test: {len(test_samples)}")

    # === Stage 2: Model Training ===
    print("\n" + "-" * 70)
    print("[Stage 2/5] Training classifier")
    print("-" * 70)
    classifier = EnvironmentStateClassifier(device=device)
    history = classifier.train_model(
        train_samples=train_samples, test_samples=test_samples,
        epochs=60, batch_size=128, lr=1e-3,
        model_save_path='./models/env_classifier_ns3.pth'
    )
    t2 = time.time()
    print(f"  Training time: {t2-t1:.1f}s")
    classifier.model.load_state_dict(torch.load('./models/env_classifier_ns3.pth'))

    # === Stage 3: Evaluation ===
    print("\n" + "-" * 70)
    print("[Stage 3/5] Classification evaluation")
    print("-" * 70)
    test_results = classifier.predict_batch(test_samples, return_probs=True)
    y_true = [r['true_id'] for r in test_results]
    y_pred = [r['predicted_id'] for r in test_results]

    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }

    env_keys = ['normal', 'obstacle', 'interference', 'rain']
    env_cns = ['Normal', 'Obstacle', 'Interference', 'Rain']
    for i, name in enumerate(env_keys):
        try:
            metrics[f'precision_{name}'] = precision_score(y_true, y_pred, labels=[i], average=None, zero_division=0)[0]
            metrics[f'recall_{name}'] = recall_score(y_true, y_pred, labels=[i], average=None, zero_division=0)[0]
            metrics[f'f1_{name}'] = f1_score(y_true, y_pred, labels=[i], average=None, zero_division=0)[0]
        except:
            metrics[f'precision_{name}'] = metrics[f'recall_{name}'] = metrics[f'f1_{name}'] = 0

    print(f"\n  Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  Weighted Precision: {metrics['precision_weighted']*100:.2f}%")
    print(f"  Weighted Recall: {metrics['recall_weighted']*100:.2f}%")
    print(f"  F1: {metrics['f1_weighted']:.4f}")

    cm = np.array(metrics['confusion_matrix'])
    print(f"  Confusion Matrix:")
    for i, name in enumerate(env_cns):
        print(f"    {name:>12s}: {' '.join([f'{cm[i][j]:>6d}' for j in range(4)])}")

    with open(os.path.join(OUTPUT_DIR, 'classification_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # === Stage 4: Radio Environment Map ===
    print("\n" + "-" * 70)
    print("[Stage 4/5] Radio environment map")
    print("-" * 70)
    rem = RadioEnvironmentMap(area_size=(400, 400), grid_resolution=(50, 50), interpolator='rbf')
    bs_positions = dataset['metadata']['base_stations']
    print(f"  BS positions: {bs_positions}")

    coverage_results = []
    for n in [1, 2, 3, 4]:
        cov = rem.compute_coverage_rate(bs_positions[:n], coverage_radius=200)
        coverage_results.append({'n_stations': n, 'coverage_rate': cov})
        print(f"  {n} stations coverage: {cov*100:.1f}%")

    np.random.seed(42)
    n_eval = min(200, len(test_samples))
    map_samples = test_samples[:n_eval]
    true_points = [[s['metadata']['rx_pos'][0], s['metadata']['rx_pos'][1]] for s in map_samples]
    true_labels = np.array([s['metadata']['env_state_id'] for s in map_samples])
    pred_labels = np.array([r['predicted_id'] for r in classifier.predict_batch(map_samples)])

    true_map = rem.generate_map(true_points, true_labels)
    pred_map = rem.generate_map(true_points, pred_labels)
    map_err = rem.compute_reconstruction_error(true_map.squeeze(), pred_map.squeeze())
    print(f"  Map MAE: {map_err['mae']:.4f}")
    print(f"  Map RMSE: {map_err['rmse']:.4f}")
    print(f"  Spatial error: {map_err['spatial_error_m']:.2f} m")

    map_metrics = {
        'coverage_single_station': coverage_results[0]['coverage_rate'],
        'coverage_multi_station_4': coverage_results[3]['coverage_rate'],
        'map_mae': map_err['mae'],
        'map_rmse': map_err['rmse'],
        'spatial_reconstruction_error_m': map_err['spatial_error_m'],
    }
    with open(os.path.join(OUTPUT_DIR, 'map_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(map_metrics, f, ensure_ascii=False, indent=2)

    # === Stage 5: Visualization ===
    print("\n" + "-" * 70)
    print("[Stage 5/5] Generating visualizations")
    print("-" * 70)
    viz = Visualizer(output_dir=OUTPUT_DIR)
    viz.plot_training_history(history)
    viz.plot_confusion_matrix(cm, metrics)
    viz.plot_feature_distribution(test_samples)
    viz.plot_performance_dashboard(metrics)
    viz.plot_multi_station_comparison(coverage_results)
    viz.plot_environment_map(pred_map, observation_points=true_points, station_positions=bs_positions,
                              title='NS-3 Data-Driven: Predicted Map',
                              save_path=os.path.join(OUTPUT_DIR, 'predicted_map.png'))
    viz.plot_environment_map(true_map, observation_points=true_points, station_positions=bs_positions,
                              title='NS-3 Data-Driven: True Map',
                              save_path=os.path.join(OUTPUT_DIR, 'true_map.png'))
    viz.plot_comparison_map(true_map, pred_map)
    t3 = time.time()
    print(f"  Viz time: {t3-t2:.1f}s")

    # === Final Report ===
    print("\n" + "=" * 70)
    print("              Final Report")
    print("=" * 70)
    report = {
        'project': 'Low-Altitude Wireless Environment Perception',
        'data_source': 'NS-3 MANET simulation',
        'run_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'accuracy': f"{metrics['accuracy']*100:.2f}%",
        'recall_weighted': f"{metrics['recall_weighted']*100:.2f}%",
        'f1_weighted': f"{metrics['f1_weighted']:.4f}",
        'coverage_4station': f"{coverage_results[3]['coverage_rate']*100:.1f}%",
        'spatial_error': f"{map_err['spatial_error_m']:.2f} m",
        'train_samples': len(train_samples),
        'test_samples': len(test_samples),
    }
    for k, v in report.items():
        print(f"  {k:>25s}: {v}")

    with open(os.path.join(OUTPUT_DIR, 'final_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}")
    print(f"  Done! Total time: {t3-t0:.1f}s")
    print(f"  Output: {os.path.abspath(OUTPUT_DIR)}")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        fp = os.path.join(OUTPUT_DIR, f)
        print(f"    - {f} ({os.path.getsize(fp)/1024:.1f} KB)")
    print(f"{'='*70}")

    return {'metrics': metrics, 'map_metrics': map_metrics, 'coverage_results': coverage_results}


if __name__ == '__main__':
    missing = check_deps()
    if missing:
        print(f"Missing deps: pip install {' '.join(missing)}")
        sys.exit(1)
    try:
        run()
    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
