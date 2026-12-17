import base64
import json

import pytest

import qwen4_benchmark as q
from common import sha256, write_json


def fixture_row(tmp_path):
    image = tmp_path / "panel.png"
    image.write_bytes(b"fixture")
    return dict(id="sample", task="alignment", prompt="Score", labels=["SLICE 1"], partition="pilot",
                files=[dict(file=str(image), sha256=sha256(image), size=[512,512])], blocks=["core"])


def answer(finish, *, thinking="analyse", score=90):
    return dict(choices=[dict(finish_reason=finish,message=dict(
        content=json.dumps(dict(score=score,reason="Court.")), reasoning_content=thinking))],
                usage=dict(prompt_tokens=8240, completion_tokens=60))


def test_truncated_result_resumes_at_larger_budget(tmp_path):
    row=fixture_row(tmp_path)
    calls=[]

    def interrupted(url, body, timeout):
        calls.append(body)
        if len(calls)==2:
            raise TimeoutError("interruption")
        return answer("length")

    with pytest.raises(TimeoutError):
        q.run_request({"url":"fixture"},tmp_path,row,"xhigh",lambda:5,interrupted)

    def completed(url, body, timeout):
        calls.append(body)
        return answer("stop")

    result=q.run_request({"url":"fixture"},tmp_path,row,"xhigh",lambda:5,completed)
    assert result["answer"]=={"score":90,"reason":"Court."}
    assert [r["max_tokens"] for r in result["attempts"]]==list(q.BUDGETS["xhigh"][:2])
    assert calls[0]["messages"]==calls[1]["messages"]==calls[2]["messages"]
    assert calls[2]["chat_template_kwargs"]["reasoning_effort"]=="xhigh"
    assert calls[2]["messages"][0]["content"][0]["image_url"]["url"].endswith(base64.b64encode(b"fixture").decode())
    assert q.run_request({"url":"fixture"},tmp_path,row,"xhigh",lambda:5,completed)==result
    assert len(calls)==3


def test_length_ceiling_preserves_failure_without_a_score(tmp_path):
    row=fixture_row(tmp_path)
    r=q.run_request({"url":"fixture"},tmp_path,row,"high",lambda:5,lambda *a,**kw:answer("length"))
    assert r["status"]=="truncated"
    assert "answer" not in r and r["effective_mode"] is None
    assert len(r["attempts"])==len(q.BUDGETS["high"])


def test_catalog_deduplicates_same_input_and_keeps_blocks(tmp_path):
    a,b=tmp_path/"a.json",tmp_path/"b.json"
    row=fixture_row(tmp_path) | {"case":1,"layout":"fusion"}
    write_json(a,dict(common="mosaic3",rows=[row]))
    write_json(b,dict(common="series16",rows=[{**row,"blocks":["placement"]}]))
    catalog=q.build_catalog((a,b))
    assert len(catalog["rows"])==1
    assert catalog["rows"][0]["blocks"]==["core","placement"]
    assert q.plan_data(catalog)["planned_requests"]==4
