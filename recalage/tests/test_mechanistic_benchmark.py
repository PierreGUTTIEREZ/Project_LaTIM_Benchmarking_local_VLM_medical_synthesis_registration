from pathlib import Path

import numpy as np
import pytest

from common import digest, read_json, write_json
from scripts.mechanistic.analyze import evaluate_model, read_predictions
from scripts.mechanistic.data import Corpus, one_frame
from scripts.mechanistic.encoder import stable_cosine
from scripts.mechanistic.evaluation import (
    binary_metrics,
    calibrate_binary,
    global_probes,
    localization,
    outer_folds,
    regression_metrics,
    summarize,
)
from scripts.mechanistic.features import cache_path, coordinates, pack_trace
from scripts.mechanistic.geometry import (
    Panel,
    factorial_deformation,
    pull_landmarks,
    visible_correspondences,
)
from scripts.mechanistic.pixels import cell_average, intensity_summary
from scripts.mechanistic.report import compare_vlms, frozen_judgments, report
from scripts.mechanistic.resolution import build_resolution
from scripts.mechanistic.scoring import score_model
from scripts.mechanistic.storage import atomic_npz, read_shard


@pytest.fixture
def protocol():
    config = read_json(Path(__file__).resolve().parents[1]/"mechanistic_config.json")
    return {**config, "test_cases": [3,4,5,6], "disk_free_floor_gib": 0, "bootstrap_replicates": 48}


def test_geometry_and_topology(protocol):
    xyz = np.indices((41,41,41)).astype(np.float32)
    volume = 2*xyz[0] + xyz[1] - xyz[2]
    lung = np.ones_like(volume,dtype=bool)
    field = np.zeros((*volume.shape,3),dtype=np.float32)
    p = np.array([[16.,20.,20.],[22.,16.,20.]])
    field[...,0] = 2
    affine = np.diag([.8,1.1,2.4,1.])
    error, registered, valid, _ = pull_landmarks(field,p,p+np.array([3,0,0]),affine)
    np.testing.assert_allclose(error,.8)
    np.testing.assert_allclose(registered,p+np.array([1,0,0]))
    assert valid.all()
    geom = dict(affine=affine, axes=dict(axial=2,coronal=1),shape=volume.shape)
    for plane, index in (("axial",20),("coronal",16)):
        panel = Panel.create(geom,plane,index,center=(20,16,20),fov=26)
        xyz_ = panel.to_voxels(panel.to_pixels(p))
        np.testing.assert_allclose(xyz_[:,panel.axes],p[:,panel.axes])
        assert visible_correspondences(panel,p,registered,error,valid)
    zero, truth, _, control = factorial_deformation(volume,lung,[20,20,20],2,0,8,2,"sham",[1,1,1])
    np.testing.assert_array_equal(zero,volume[:,:,20].T)
    assert not truth.any() and control["j_min"] == 1
    _, folded, _, yes = factorial_deformation(volume,lung,[20,20,20],2,0,8,4,"compress",[1,1,1])
    _, not_folded, _, no = factorial_deformation(volume,lung,[20,20,20],2,0,8,1,"shear",[1,1,1])
    assert folded.any() and yes["j_min"] < 0 and yes["fold_mm3"] >= folded.sum()
    assert not not_folded.any() and no["j_min"] > protocol["jacobian_tolerance"]
    comparable = xyz[0]*.2
    # For an affine compression along X, J = 1 - 0.2.
    field[...,0] = -comparable
    np.testing.assert_allclose((1+np.gradient(field[...,0],axis=0)),.8,atol=1e-6)


def test_projection_and_metrics(protocol):
    a = np.array([[1.,0.],[0.,0.]],np.float32)
    np.testing.assert_allclose(stable_cosine(a,a[:1]),[0.,np.nan],equal_nan=True)
    assert binary_metrics([dict(actual=1,score=.9)])["auroc"] is None
    rows = [dict(actual=1.,score=0.,parent=[1]),dict(actual=2.,score=0.,parent=[1]),
            dict(actual=1.03,score=0.,parent=[1])]
    scores = regression_metrics(rows,protocol)
    assert scores["ranking"] == .5 and scores["pairs"] == 2 and np.isclose(scores["mae"],1.3433333333)
    coords, valid = coordinates((4,4),dict(processed_size=[4,4], content_box=[0,1,4,3],
                                           input_bounds=[0.,0.,1.,1.]))
    assert valid.sum() == 8
    np.testing.assert_allclose(coords[1,0],[.125,.25])
    mask = np.array([[[0,1],[0,0]]],bool)
    assert localization(mask.astype(float),np.ones_like(mask),mask,[2,3])["iou"] == 1
    assert cell_average(mask[0],(1,1))[0,0] == .25
    x = np.arange(64,dtype=np.float32).reshape(8,8)
    identical = intensity_summary(x,x,np.ones_like(x,bool),64)
    assert identical["mae"] == 0 and np.isclose(identical["ssim"],1)
    cuts = calibrate_binary(np.array([0,1,0,1]),np.array([.1,.9,.2,.8]),np.array([1,1,2,2]),protocol)
    assert all(v is None for v in cuts["low_fpr"].values())


def test_probe_signal_grouping_and_permutation(protocol):
    rng = np.random.default_rng(protocol["seed"])
    data = [dict(key=f"{case}-{n}",case=case,parent=[case],format="whole",family="fixture",
                 label="positive" if n%2 else "hard_negative",reference=None,
                 candidate=np.r_[n%2,rng.normal(size=7)].astype(np.float32))
            for case in range(1,7) for n in range(60)]
    data.append({**data[0],"key":"ambiguous","label":"ambiguous","case":3})
    heldout, fits = global_probes(data,"label","single","raw_linear_controlled",protocol)
    assert {v["case"] for v in heldout} == set(protocol["test_cases"])
    assert all(v["test_case"] not in v["train_cases"] for v in fits)
    assert all(v["key"] != "ambiguous" for v in heldout)
    assert summarize(heldout,"binary",protocol)["macro"]["auroc"]["mean"] > .99
    shuffled_auc = []
    for seed in range(protocol["seed"],protocol["seed"]+5):
        trial = {**protocol,"seed":seed}
        shuffled, _ = global_probes(data,"label","single","raw_linear_controlled",trial,shuffled=True)
        shuffled_auc.append(summarize(shuffled,"binary",trial)["macro"]["auroc"]["mean"])
    assert .3 < np.mean(shuffled_auc) < .7


def test_archived_verdicts_report_operating_points(tmp_path, protocol):
    features = tmp_path/"features"
    write_json(features/"qwen"/"encoder.json",dict(judge_digest="fixture"))
    examples, predictions, notes = [], [], []
    for i, (label, verdict, status, probability) in enumerate((
        ("positive","yes","ok",.9), ("witness","no","ok",.8),
        ("positive","uncertain","ok",.1), ("witness",None,"truncated",.5),
    )):
        key = str(i)
        examples.append(dict(key=key,case=3,task="folds",label=label,parent=[3,"site"],
                             source_partition="exploratory",vlm_id=key))
        predictions.append(dict(key=key,task="folds",format="mosaic3",regime="vlm_native",
                                stage="llm_visual_input",method="raw_linear_controlled",family_holdout=None,
                                target="label",mode="single",actual=int(label == "positive"),
                                score=probability,threshold=.5))
        notes.append(dict(id=key,mode="off",score=None,status=status,defect=verdict))
    snapshot = dict(partitions=dict(exploratory=dict(qwen=dict(assets="fixture",notes=notes,modes=["off"]))))
    [result] = compare_vlms(snapshot,examples,{"qwen":predictions},protocol,features)
    assert result["common"] == 2 and result["uncertain"] == 1
    assert result["statuses"] == {"ok":3,"truncated":1}
    assert result["common_labels"] == {"positive":1,"witness":1}
    assert result["vlm_taux"]["counts"] == {"tp":1,"fp":0,"tn":1,"fn":0}
    assert result["probe_taux"]["macro"]["fpr"]["mean"] == 1
    assert "auroc" not in result["vlm_taux"]["macro"]


def test_score_resume_and_report(tmp_path, protocol):
    dataset, cache = tmp_path/"dataset", tmp_path/"features"
    view = dict(processed_size=[512,512],content_box=[0,0,512,512],
                input_bounds=[0.,0.,1.,1.],role="overview")
    stamp = dict(fixture=True, device="cpu")
    write_json(cache/"qwen"/"extraction.json",stamp)
    panel = Panel.create(dict(affine=np.eye(4),axes=dict(axial=2),shape=(32,32,8)),"axial",4)
    examples = []
    rng = np.random.default_rng(42)
    for case in range(2,7):
        body = np.ones((32,32),bool)
        roi = panel.render(body,mask=True)
        baseline = (rng.standard_normal((32,32))*50 - 560).astype(np.float32)
        corpus = Corpus(dataset,case)
        for variant in ("compress","shear"):
            positive = variant == "compress"
            region = np.zeros((32,32),bool)
            region[13:19,13:19] = positive
            altered = baseline + 60*region
            frame = one_frame(panel,panel.render(altered),panel.render(baseline),roi,roi,
                              panel.render(region,mask=True),altered,baseline,body)
            corpus.add(dict(task="folds",family="factorial",regime="controlled",format="plein_champ",
                            variant=variant,orientation="axial",parent=[case],site=0,
                            label="positive" if positive else "hard_negative",label_3d="positive" if positive else "hard_negative",
                            nominal_diameter_mm=8,nominal_amplitude_mm=2,metrics=dict(fold_mm3=float(region.sum())),
                            source_partition=None,vlm_id=None,vlm_control_id=None,target_mm3=None),[frame])
        examples.extend(corpus.rows)
        for example in corpus.rows:
            frame = example["frames"][0]
            for key in (frame["candidate"],frame["reference"]):
                folder = cache_path(cache,"qwen",key)
                if read_shard(folder,key,digest(stamp)):
                    continue
                folded = key == frame["candidate"] and example["label"] == "positive"
                grid = np.ones((8,8,4),np.float32)
                grid[3:5,3:5,0] += 5*folded
                trace = [dict(stage="llm_visual_input",node="actual_projector",view=0,array=grid,grid=grid)]
                arrays, stages = pack_trace([view],trace,protocol,True,True,[])
                path = folder/f"{key}.npz"
                checksum = atomic_npz(path,arrays)
                write_json(path.with_suffix(".json"),dict(key=key,fingerprint=digest(stamp),sha256=checksum,
                                                         stages=stages,views=[view]))
    scores, output = tmp_path/"scoring", tmp_path/"evaluation"/"qwen"
    first = score_model(examples,dataset,cache,"qwen",scores,protocol,"fixture")
    second = score_model(examples,dataset,cache,"qwen",scores,protocol,"fixture")
    assert first["scored"] == second["scored"] == len(examples)
    results = evaluate_model(examples,scores/"qwen",output,protocol,stamp,["llm_visual_input"])
    assert results["branches"]
    assert evaluate_model(examples,scores/"qwen",output,protocol,stamp,["llm_visual_input"]) == results
    p = [r for branch in results["branches"]
         for r in read_predictions(output/"experiments"/branch/"predictions.jsonl.gz")]
    assert p and {r["case"] for r in p} == set(protocol["test_cases"])
    out = tmp_path/"report"
    frozen_judgments(dataset,examples,tmp_path,["qwen","gemma"],out/"jugements-figes.json")
    assert report(out,dataset,examples,{"qwen":output},{"qwen":scores/"qwen"},protocol,tmp_path)["models"] == ["qwen"]
    assert (out/"figures.pdf").read_bytes().startswith(b"%PDF")
    assert (out/"comparatif-apparie.csv").exists()
    expanded, added = build_resolution(dataset,examples,stamp,protocol)
    assert len(expanded) == 3*len(examples)
    assert "resolution_sha" in added
    for _, train, test in outer_folds(expanded,protocol):
        assert all(expanded[i].get("resolution_px") is None for i in train)
        assert any(expanded[i].get("resolution_px") == 128 for i in test)
    assert build_resolution(dataset,examples,stamp,protocol) == (expanded,added)
