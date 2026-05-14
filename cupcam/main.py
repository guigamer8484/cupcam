from __future__ import annotations

import time

import cv2

from cupcam.alerts import AlertManager
from cupcam.camera import Webcam
from cupcam.detection import FaceAnalyzer, MovementAnalyzer, PeopleDetector, PoseAnalyzer, VisualMetrics
from cupcam.engagement import EngagementCalculator
from cupcam.graphs import EngagementPlotter
from cupcam.insights import InsightGenerator
from cupcam.storage import SQLiteStorage
from cupcam.utils import AppConfig, draw_overlay


def run() -> None:
    config = AppConfig()
    storage = SQLiteStorage(config.database_path)
    session_id = storage.create_session()

    camera = Webcam(
        camera_index=config.camera_index,
        width=config.camera_width,
        height=config.camera_height,
    )
    people_detector = PeopleDetector(model_name=config.yolo_model)
    face_analyzer = FaceAnalyzer()
    pose_analyzer = PoseAnalyzer()
    movement_analyzer = MovementAnalyzer()
    engagement = EngagementCalculator()
    alert_manager = AlertManager()

    last_people_metrics = None
    last_saved_at = 0.0
    frame_index = 0

    try:
        camera.open()
        print("[CUPCAM] Aula iniciada. Pressione 'q' para encerrar.")

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("[CUPCAM] Falha ao capturar frame da camera.")
                break

            if frame_index % config.detection_interval_frames == 0 or last_people_metrics is None:
                last_people_metrics = people_detector.detect(frame)

            faces = face_analyzer.analyze(frame)
            pose = pose_analyzer.analyze(frame)
            movement_score, abrupt_motion = movement_analyzer.analyze(frame)

            visual_metrics = VisualMetrics(
                people=last_people_metrics,
                faces=faces,
                pose=pose,
                movement_score=movement_score,
                abrupt_motion=abrupt_motion,
            )
            result = engagement.calculate(visual_metrics)
            alert = alert_manager.evaluate(result)
            if alert is not None:
                storage.save_alert(session_id, alert)

            now = time.time()
            if now - last_saved_at >= config.metric_interval_seconds:
                storage.save_metric(session_id, visual_metrics, result)
                last_saved_at = now

            output = draw_overlay(frame, visual_metrics, result, alert_manager)
            cv2.imshow("CUPCAM MVP - apoio pedagogico coletivo", output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            frame_index += 1

    finally:
        camera.release()
        storage.finish_session(session_id)

        metrics = storage.get_metrics(session_id)
        alerts = storage.get_alerts(session_id)
        insights = InsightGenerator().generate(metrics, alerts)
        storage.save_insights(session_id, insights)
        graph_path = EngagementPlotter(config.assets_dir).create(session_id, metrics, alerts)

        print(f"[CUPCAM] Aula encerrada. Sessao: {session_id}")
        if graph_path is not None:
            print(f"[CUPCAM] Grafico gerado em: {graph_path}")
        print("[CUPCAM] Insights:")
        for insight in insights:
            print(f"- {insight}")
        storage.close()


if __name__ == "__main__":
    run()
