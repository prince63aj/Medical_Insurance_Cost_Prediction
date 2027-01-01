"""Check an already running hosted service with temporary test credentials."""
import os
import sys
import json
import base64
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def check(base):
    login = base64.b64encode(("viewer:" + os.environ["DASHBOARD_PASSWORD"]).encode()).decode()
    headers = {"Authorization":"Basic "+login, "X-ChargeScope":"browser",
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
    expect("/", 401)
    assert b'id="root"' in expect("/", 200, headers)
    expect("/v1/monitoring", 401, headers)
    expect("/v1/analytics", 401)
    expect("/v1/analytics", 200, headers)
    person = dict(age=35, sex="female", bmi=26., children=1, smoker="no", region="northeast")
    expect("/v1/predict", 401, profile=person)
    data = json.loads(expect("/v1/predict?details=true", 200, headers, person))
    assert len(data["contributions"]) == 6
    print("Hosted access and prediction tests passed")


if __name__ == "__main__":
    check(sys.argv[1])
