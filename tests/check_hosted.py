"""Check an already running hosted service as a public visitor."""
import sys
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def check(base):
    headers = {"X-ChargeScope":"browser",
               "Sec-Fetch-Site":"same-origin", "Content-Type":"application/json"}

    def expect(path, status, auth=None, profile=None):
        payload = json.dumps(profile).encode() if profile else None
        try:
            result = urlopen(Request(base+path, data=payload, headers=auth or {}), timeout=20)
        except HTTPError as error:
            result = error
        assert result.status == status, (path, result.status)
        return result.read()

    expect("/health/ready", 200)
    assert b'id="root"' in expect("/", 200)
    expect("/v1/monitoring", 401, headers)
    expect("/v1/predictions/00000000-0000-0000-0000-000000000000", 401, headers)
    expect("/v1/analytics", 401)
    expect("/v1/analytics", 200, headers)
    person = dict(age=35, sex="female", bmi=26., children=1, smoker="no", region="northeast")
    expect("/v1/predict", 401, profile=person)
    data = json.loads(expect("/v1/predict?details=true", 200, headers, person))
    assert len(data["contributions"]) == 6
    assert data["prediction_id"] is None
    assert expect("/v1/report", 200, headers, person).startswith(b"%PDF-")
    print("Hosted access and prediction tests passed")


if __name__ == "__main__":
    check(sys.argv[1])
