#!/usr/bin/env python3
"""
Final Pipeline - Hand-drawn Circuit Recognition
Location: ~/projects/letsgo/final_pipeline.py

Usage:
    cd ~/projects/letsgo
    python final_pipeline.py --image images/test.png --model v1_yolov8 --api-key $OPENAI_API_KEY
"""

import os, sys, json, shutil, subprocess, argparse
from datetime import datetime
import cv2
import numpy as np
import torch
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LETSGO_ROOT = SCRIPT_DIR
WEIGHTS_ROOT = os.path.join(LETSGO_ROOT, 'weights')
YOLOV5_ROOT = os.path.join(LETSGO_ROOT, 'yolov5')
MPUTAK_ROOT = os.path.join(LETSGO_ROOT, 'mputak')
RESULTS_ROOT = os.path.join(LETSGO_ROOT, 'results')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASALA_ROOT = os.path.join(BASE_DIR, "masala")

MODEL_CONFIGS = {
    'v1_yolov5': {'weights': 'cghd_v1_yolov5m/weights/best.pt', 'backend': 'yolov5',
        'class_names': ['Resistor','Capacitor','Inductor','Voltage_Source','Current_Source','Ground','Diode','BJT','MOSFET','Op-Amp']},
    'v1_yolov8': {'weights': 'cghd_v1_yolov8m/weights/best.pt', 'backend': 'yolov8',
        'class_names': ['Resistor','Capacitor','Inductor','Voltage_Source','Current_Source','Ground','Diode','BJT','MOSFET','Op-Amp']},
    'v15_yolov5': {'weights': 'cghd_v15_16cls_yolov5m/weights/best.pt', 'backend': 'yolov5',
        'class_names': ['Resistor','Capacitor','Inductor','Voltage_Source','Current_Source','Ground','Diode','BJT','MOSFET','Op-Amp','LED','Zener_Diode','Transformer','Crystal','Switch','Fuse']},
    'v15_yolov8': {'weights': 'cghd_v15_16cls_yolov8m/weights/best.pt', 'backend': 'yolov8',
        'class_names': ['Resistor','Capacitor','Inductor','Voltage_Source','Current_Source','Ground','Diode','BJT','MOSFET','Op-Amp','LED','Zener_Diode','Transformer','Crystal','Switch','Fuse']},
}

def load_yolo_model(model_name):
    config = MODEL_CONFIGS[model_name]
    weights_path = os.path.join(WEIGHTS_ROOT, config['weights'])
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    print(f"  Loading: {weights_path}")

    if config['backend'] == 'yolov5':
        if YOLOV5_ROOT not in sys.path:
            sys.path.insert(0, YOLOV5_ROOT)
        from models.common import DetectMultiBackend
        from utils.torch_utils import select_device
        device = select_device('0' if torch.cuda.is_available() else 'cpu')
        model = DetectMultiBackend(weights_path, device=device)
    else:
        from ultralytics import YOLO
        model = YOLO(weights_path)
    return model, config

def run_yolo_detection(model, image, config, conf=0.25):
    if config['backend'] == 'yolov5':
        if YOLOV5_ROOT not in sys.path:
            sys.path.insert(0, YOLOV5_ROOT)
        from utils.general import non_max_suppression, scale_boxes
        from utils.augmentations import letterbox

        img = letterbox(image, 640, stride=32, auto=True)[0]
        img = img.transpose((2,0,1))[::-1]
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(model.device).float() / 255.0
        if len(img.shape) == 3:
            img = img[None]

        pred = model(img)
        pred = non_max_suppression(pred, conf, 0.45)

        detections = []
        if len(pred[0]):
            det = pred[0]
            det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], image.shape).round()
            for *xyxy, c, cls in det:
                x1, y1, x2, y2 = map(int, xyxy)
                cid = int(cls)
                detections.append({'bbox': [x1,y1,x2,y2], 'confidence': float(c), 'class_id': cid,
                    'class_name': config['class_names'][cid] if cid < len(config['class_names']) else f'class{cid}',
                    'xcenter': (x1+x2)/2, 'ycenter': (y1+y2)/2, 'width': x2-x1, 'height': y2-y1})
        return detections
    else:
        results = model(image, conf=conf, verbose=False)
        detections = []
        for r in results[0].boxes:
            bbox = r.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, bbox)
            cid = int(r.cls[0])
            detections.append({'bbox': [x1,y1,x2,y2], 'confidence': float(r.conf[0]), 'class_id': cid,
                'class_name': config['class_names'][cid] if cid < len(config['class_names']) else f'class{cid}',
                'xcenter': (x1+x2)/2, 'ycenter': (y1+y2)/2, 'width': x2-x1, 'height': y2-y1})
        return detections

def detect_junctions(image, detections):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.ones(gray.shape, dtype=np.uint8) * 255
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        mask[max(0,y1-5):min(mask.shape[0],y2+5), max(0,x1-5):min(mask.shape[1],x2+5)] = 0
    edges = cv2.bitwise_and(cv2.Canny(gray, 50, 150), mask)
    dilated = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    junctions = []
    for cnt in contours:
        M = cv2.moments(cnt)
        if M['m00'] > 0:
            cx, cy = int(M['m10']/M['m00']), int(M['m01']/M['m00'])
            if cv2.contourArea(cnt) > 10:
                junctions.append({'x': cx, 'y': cy, 'area': cv2.contourArea(cnt)})
    return junctions

def run_mputak(image_path, output_dir):
    print("\n[4/6] Running mputak (.asc generation)...")

    #
    if not os.path.isabs(image_path):
        abs_image_path = os.path.join(LETSGO_ROOT, image_path)
    else:
        abs_image_path = image_path

    abs_output_dir = output_dir

    #
    if MPUTAK_ROOT not in sys.path:
        sys.path.insert(0, MPUTAK_ROOT)

    try:
        #
        from hyobeen_fixed import run_mputak_pipeline

        print(f"  [mputak] Image       : {abs_image_path}")
        print(f"  [mputak] Output dir  : {abs_output_dir}")

        #
        asc_path = run_mputak_pipeline(abs_image_path, abs_output_dir, debug=False)

        #
        if asc_path and os.path.exists(asc_path):
            print(f"  [OK] {asc_path}")
            return asc_path
        else:
            print("  [ERROR] ltspice_final.asc not generated")
            return None

    except Exception as e:
        print(f"  [ERROR] mputak import/execute failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_masala_chai(image_path, output_dir, api_key):
    print("\n[5/6] Running masala-chai (netlist generation)...")

    orig_dir = os.getcwd()
    orig_sys_path = list(sys.path)

    # Resolve paths before os.chdir(masala_root) below, so a relative
    # --output (or image path) still points where the user meant.
    image_path = os.path.abspath(image_path)
    output_dir = os.path.abspath(output_dir)

    try:
        masala_root = MASALA_ROOT
        print(f"  [masala] Root       : {masala_root}")

        # Change working directory to masala root
        os.chdir(masala_root)

        # Ensure masala root is in sys.path
        if masala_root not in sys.path:
            sys.path.insert(0, masala_root)

        from main import main as masala_main
        from run import extract_code
        from PIL import Image as PILImage

        masala_out = os.path.join(output_dir, "masala_output")
        os.makedirs(masala_out, exist_ok=True)

        img_original = np.array(PILImage.open(image_path))
        shutil.copy2(image_path, os.path.join(masala_out, "scanned_circuit.png"))

        print("  Component detection...")
        result = masala_main(masala_out, img_original, os.path.basename(image_path))

        if result and len(result) >= 3:
            rebuilt, detected, nodes = result[0], result[1], result[2]
            if rebuilt is not None:
                PILImage.fromarray(rebuilt).save(
                    os.path.join(output_dir, "rebuilt_circuit.png")
                )
            if detected is not None:
                PILImage.fromarray(detected).save(
                    os.path.join(output_dir, "detected_components.png")
                )
            if nodes is not None:
                PILImage.fromarray(nodes).save(
                    os.path.join(output_dir, "nodes_terminals.png")
                )

        print("  Generating netlist with GPT-4...")

        annotated = os.path.join(output_dir, "nodes_terminals.png")
        if not os.path.exists(annotated):
            annotated = image_path

        netlist = extract_code(
            image_path=image_path,
            annotated_image_path=annotated,
            verbose=True,
            api_key=api_key,
        )

        netlist_path = os.path.join(output_dir, "spice.txt")
        with open(netlist_path, "w") as f:
            f.write(netlist)

        print(f"  [OK] {netlist_path}")
        return netlist_path

    except Exception as e:
        print(f"  [ERROR] {e}")
        import traceback
        traceback.print_exc()
        return None

    finally:
        os.chdir(orig_dir)
        sys.path = orig_sys_path


def run_semantic(netlist_path, output_dir, api_key=None):
    print("\n[6/6] Running semantic analysis...")

    if not netlist_path or not os.path.exists(netlist_path):
        print("  [SKIP] No netlist")
        return None

    try:
        from masala.semantic.validation import run_semantic as _run_semantic

        result = _run_semantic(netlist_path)

        out_path = os.path.join(output_dir, "semantic_analysis.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        print(f"  [OK] {out_path}")
        return out_path

    except ImportError as e:
        print("  [SKIP] Semantic module import failed:", e)
        return None
    except Exception as e:
        print("  [SKIP] Semantic analysis failed:", e)
        return None


def save_visualization(image, detections, path):
    img = image.copy()
    colors = {'Resistor':(255,0,0), 'Capacitor':(0,255,0), 'Inductor':(0,0,255),
        'Voltage_Source':(255,255,0), 'Current_Source':(255,0,255), 'Ground':(128,0,128),
        'Diode':(0,255,255), 'BJT':(255,128,0), 'MOSFET':(128,255,0), 'Op-Amp':(0,128,255)}
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        color = colors.get(det['class_name'], (255,255,255))
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
        cv2.putText(img, f"{det['class_name']}:{det['confidence']:.2f}", (x1,y1-5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.imwrite(path, img)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--model', default='v1_yolov8', choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--output', default=None)
    parser.add_argument('--api-key', default=None)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--skip-mputak', action='store_true')
    parser.add_argument('--skip-masala', action='store_true')
    parser.add_argument('--skip-semantic', action='store_true')
    args = parser.parse_args()

    if not args.api_key:
        args.api_key = os.environ.get('OPENAI_API_KEY')
    if not args.api_key and not args.skip_masala:
        print("[WARNING] No API key. Skipping masala-chai.")
        args.skip_masala = True

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output or os.path.join(RESULTS_ROOT, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print("="*70)
    print("FINAL CIRCUIT RECOGNITION PIPELINE")
    print("="*70)
    print(f"Input: {args.image}")
    print(f"Model: {args.model}")
    print(f"Output: {output_dir}")
    print("="*70)

    # 1. Load image
    print("\n[1/6] Loading image...")
    image_path = args.image
    if not os.path.isabs(image_path):
        image_path = os.path.join(LETSGO_ROOT, image_path)

    if not os.path.exists(image_path):
        print(f"[ERROR] Not found: {image_path}")
        return 1

    image = cv2.imread(image_path)
    if image is None:
        print("[ERROR] Failed to load")
        return 1

    shutil.copy2(image_path, os.path.join(output_dir, 'input_image.png'))
    print(f"  [OK] {image.shape}")

    # 2. YOLO
    print("\n[2/6] YOLO detection...")
    model, config = load_yolo_model(args.model)
    detections = run_yolo_detection(model, image, config, args.conf)
    print(f"  [OK] {len(detections)} components")

    save_visualization(image, detections, os.path.join(output_dir, 'yolo_detection.png'))
    with open(os.path.join(output_dir, 'detections.json'), 'w') as f:
        json.dump(detections, f, indent=2)

    # 3. Junctions
    print("\n[3/6] Junction detection...")
    junctions = detect_junctions(image, detections)
    print(f"  [OK] {len(junctions)} junctions")
    with open(os.path.join(output_dir, 'junctions.json'), 'w') as f:
        json.dump(junctions, f, indent=2)

    # 4. mputak
    asc_path = None
    if not args.skip_mputak:
        asc_path = run_mputak(image_path, output_dir)
    else:
        print("\n[4/6] Skipping mputak")

    # 5. masala-chai
    netlist_path = None
    if not args.skip_masala:
        netlist_path = run_masala_chai(image_path, output_dir, args.api_key)
    else:
        print("\n[5/6] Skipping masala-chai")

    # 6. semantic
    semantic_path = None
    if not args.skip_semantic and netlist_path and args.api_key:
        semantic_path = run_semantic(netlist_path, output_dir, args.api_key)
    else:
        print("\n[6/6] Skipping semantic")

    # Stats
    stats = {
        'timestamp': timestamp, 'input': args.image, 'model': args.model,
        'image_size': list(image.shape), 'components': len(detections), 'junctions': len(junctions),
        'by_class': {}, 'outputs': {
            'yolo_detection': 'yolo_detection.png', 'detections': 'detections.json',
            'junctions': 'junctions.json', 'asc': 'ltspice_final.asc' if asc_path else None,
            'netlist': 'spice.txt' if netlist_path else None,
            'semantic': 'semantic_analysis.json' if semantic_path else None
        }
    }
    for d in detections:
        stats['by_class'][d['class_name']] = stats['by_class'].get(d['class_name'], 0) + 1

    with open(os.path.join(output_dir, 'sample_statistics.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"Components: {len(detections)}")
    print(f"Junctions: {len(junctions)}")
    if stats['by_class']:
        print("\nClasses:")
        for cls, cnt in sorted(stats['by_class'].items()):
            print(f"  - {cls}: {cnt}")
    print(f"\nOutputs: {output_dir}")
    print("="*70)
    return 0

if __name__ == '__main__':
    sys.exit(main())