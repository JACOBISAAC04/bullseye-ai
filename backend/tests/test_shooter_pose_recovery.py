import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from app.analysis import shooter_pose_recovery as rec


def box(x0,y0,x1,y1, confidence=.9):
    return {"class_id":0, "confidence":confidence, "bbox_xyxy":[x0,y0,x1,y1]}


def ball(x,y,d=10):
    return {"x":x,"y":y,"x1":x-d/2,"x2":x+d/2,"y1":y-d/2,"y2":y+d/2}


class ShooterRecoveryTests(unittest.TestCase):
    def test_box_same(self):
        self.assertAlmostEqual(rec.bbox_iou((0,0,10,10),(0,0,10,10)),1)

    def test_box_separate(self):
        self.assertEqual(rec.bbox_iou((0,0,10,10),(15,15,25,25)),0)

    def test_closest_to_ball_beats_high_confidence_bystander(self):
        cs = [((0,0,60,150),.99),((200,0,260,150),.4)]
        self.assertEqual(rec.choose_person(cs,ball(220,50)),cs[1][0])

    def test_prior_track_locked_to_same_person(self):
        cs = [((0,0,60,150),.99),((200,0,260,150),.5)]
        self.assertEqual(rec.choose_person(cs,ball(20,60),cs[1][0]),cs[1][0])

    def test_refuses_jump_to_bystander(self):
        cs = [((0,0,60,150),.99)]
        self.assertIsNone(rec.choose_person(cs,ball(20,60),(200,0,260,150)))

    def test_ambiguous_people_refused(self):
        cs = [((0,0,70,140),.8),((20,0,90,140),.7)]
        self.assertIsNone(rec.choose_person(cs,ball(40,50)))

    def test_far_ball_not_associated(self):
        cs = [((0,0,50,100),.9)]
        self.assertIsNone(rec.choose_person(cs,ball(500,50)))

    def test_missing_ball_not_associated(self):
        self.assertIsNone(rec.choose_person([((0,0,50,100),.9)],None))

    def test_bad_boxes_filtered(self):
        frame={"detections":[box(0,0,0,0),box(2,2,50,90),
                             {"class_id":0,"confidence":.99,"bbox_xyxy":[float("nan"),0,20,90]},
                             {"class_id":1,"confidence":.8,"bbox_xyxy":[0,0,100,100]}]}
        self.assertEqual(len(rec.person_candidates(frame,100,100)),1)

    def test_margin_box(self):
        self.assertEqual(rec._crop_box((50,50,150,250),200,300),(15,0,185,280))

    def test_detect_wrist_proximity(self):
        p={"pose_detected":True,"left_wrist":{"x":105,"y":101}}
        self.assertTrue(rec._pose_near_ball(p,ball(100,100)))
        self.assertFalse(rec._pose_near_ball(p,ball(400,100)))

    def test_direct_consecutive_run(self):
        good={"pose_detected":True,"right_wrist":{"x":20,"y":20}}
        poses=[good for _ in range(7)]
        bs=[ball(20,20),ball(20,20),None,ball(20,20),ball(20,20),ball(20,20),None]
        self.assertEqual(rec.recovered_wrist_runs(poses,bs),3)

    def test_mismatched_cached_detections_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"detections.json"
            path.write_text(json.dumps({"video":{"filename":"other.mp4","width":640,
                "height":480,"frame_count":2},"frames":[]}))
            with self.assertRaises(ValueError):
                rec.read_detection_frames(path,"video9.mp4",640,480,2)

    def test_cached_person_boxes(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"detections.json"
            path.write_text(json.dumps({"video":{"filename":"video9.mp4","width":640,
                "height":480,"frame_count":2},
                "frames":[{"frame":1,"detections":[box(2,2,60,80)]}]}))
            data=rec.read_detection_frames(path,"video9.mp4",640,480,2)
            self.assertEqual(len(data),2)
            self.assertEqual(len(data[1]["detections"]),0)

    def test_pose_mapping_to_absolute_coordinates(self):
        class PoseLandmark:
            pass
        lm=[]
        for side in ("LEFT","RIGHT"):
            for j in rec.KEY_JOINTS:
                setattr(PoseLandmark, f"{side}_{j.upper()}",len(lm))
                lm.append(types.SimpleNamespace(x=.5,y=.5,z=.1,visibility=.9))
        result=rec.pose_from_landmarks(lm,(100,50,300,250),640,480,10,50,PoseLandmark)
        self.assertTrue(result["pose_detected"])
        self.assertEqual(result["left_wrist"]["x"],200)
        self.assertEqual(result["right_hip"]["y"],150)
        self.assertEqual(result["right_hip"]["visibility"],.9)
        self.assertEqual(result["frame"],10)
        # All landmarks on one point: zero-length segments give no angle.
        for side in ("left","right"):
            for joint in ("elbow","hip","knee"):
                self.assertIsNone(result[f"{side}_{joint}_angle"])

    def test_recovered_angles_are_pixel_space_and_visibility_gated(self):
        class PoseLandmark:
            pass
        # Crop 200x100 px: a normalised right angle is not a pixel right angle.
        spots={"SHOULDER":(.5,.2),"ELBOW":(.5,.6),"WRIST":(.9,.6),
               "HIP":(.5,.9),"KNEE":(.6,1.),"ANKLE":(.6,1.),"INDEX":(.95,.6)}
        lm=[]
        for side in ("LEFT","RIGHT"):
            for j in rec.KEY_JOINTS:
                setattr(PoseLandmark, f"{side}_{j.upper()}",len(lm))
                x,y=spots[j.upper()]
                vis=.3 if (side,j)==("LEFT","wrist") else .9
                lm.append(types.SimpleNamespace(x=x,y=y,z=0.,visibility=vis))
        result=rec.pose_from_landmarks(lm,(0,0,200,100),640,480,1,30,PoseLandmark)
        # Pixels: shoulder (100,20), elbow (100,60), wrist (180,60) -> 90 deg.
        self.assertAlmostEqual(result["right_elbow_angle"],90.0,places=6)
        self.assertIsNone(result["left_elbow_angle"])   # wrist visibility .3

    def test_insufficient_multi_person_returns_original_without_mediapipe(self):
        # Case tested as pure precondition when real media dependencies available.
        self.assertEqual(
            rec.choose_person([((0,0,100,100),.9)], ball(500,500)), None)

    def test_no_improvement_must_not_confirm_shot(self):
        direct=[{"ball_detected":True,"ball":ball(20,20)}]*4
        original=[{"pose_detected":True,"left_wrist":{"x":20,"y":20}}]*4
        stats={"status":"completed","longest_direct_near_wrist_run":4}
        with patch.object(rec,"recover_pose",return_value=(original,stats)):
            pose,shot,diagnostics=rec.try_recover_shots(
                "unused","unused",original,direct,direct,[],[],30)
        self.assertIsNone(pose)
        self.assertIsNone(shot)
        self.assertEqual(diagnostics["status"],"no_improved_shooter_possession")

    def test_requires_direct_release(self):
        direct=[{"ball_detected":True,"ball":ball(20,20)}]*4
        original=[{"pose_detected":False}]*4
        recovered=[{"pose_detected":True,"left_wrist":{"x":20,"y":20}}]*4
        stats={"status":"completed","longest_direct_near_wrist_run":4}
        fake_tracker=types.ModuleType("app.analysis.shot_tracker")
        class MockTracker:
            def detect(self,*args,**kwargs):
                return {"shots":[{"shot_number":1,"release_frame":10}]}
        fake_tracker.ShotTracker=MockTracker
        with patch.object(rec,"recover_pose",return_value=(recovered,stats)):
            with patch.dict(sys.modules,{"app.analysis.shot_tracker":fake_tracker}):
                pose,shot,diagnostics=rec.try_recover_shots(
                    "unused","unused",original,direct,direct,[],[],30)
        self.assertIsNone(pose)
        self.assertIsNone(shot)
        self.assertEqual(diagnostics["status"],"release_not_directly_observed")

    def test_direct_release_accepted_only_after_hoop_tracker(self):
        direct=[{"ball_detected":True,"ball":ball(20,20)}]*4
        original=[{"pose_detected":False}]*4
        recovered=[{"pose_detected":True,"left_wrist":{"x":20,"y":20}}]*4
        stats={"status":"completed","longest_direct_near_wrist_run":4}
        fake_tracker=types.ModuleType("app.analysis.shot_tracker")
        class MockTracker:
            def detect(self,*args,**kwargs):
                return {"shots":[{"shot_number":1,"release_frame":3}]}
        fake_tracker.ShotTracker=MockTracker
        with patch.object(rec,"recover_pose",return_value=(recovered,stats)):
            with patch.dict(sys.modules,{"app.analysis.shot_tracker":fake_tracker}):
                pose,shot,diagnostics=rec.try_recover_shots(
                    "unused","unused",original,direct,direct,[],[],30)
        self.assertIsNotNone(shot)
        self.assertEqual(diagnostics["status"],"flight_confirmed_recovery")


if __name__=="__main__":
    unittest.main()
