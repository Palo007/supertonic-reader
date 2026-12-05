# -*- coding: utf-8 -*-
"""Cloud Run function: remove billing from the TTS project at the first cent.

The BACKUP lock. The app's own counter (cloud_quota.py) is the main one: it
refuses before a request is sent. This catches what the app cannot see - a
key used somewhere else, a test call from the Cloud console.

A Cloud Billing budget posts its current cost to a Pub/Sub topic several
times a day. When that cost reaches THRESHOLD, this function unlinks the
billing account from the project. With no billing account the project cannot
spend anything, and Text-to-Speech stops answering until you link it again.

Google warns the notifications lag behind real usage, so this alone is not a
guarantee - which is why it is the backup and not the lock.

Environment:
  TARGET_PROJECT  the project id to cut off (required)
  THRESHOLD       cost that triggers it, in the budget's currency (default 0.01)
  DRY_RUN         "1" = only log what it would do (use it for the first test)
"""

import base64
import json
import os

import functions_framework
from google.cloud import billing_v1


@functions_framework.cloud_event
def stop_billing(cloud_event):
    msg = json.loads(base64.b64decode(cloud_event.data["message"]["data"]).decode("utf-8"))
    cost = float(msg.get("costAmount", 0))
    threshold = float(os.environ.get("THRESHOLD", "0.01"))
    project = os.environ["TARGET_PROJECT"]
    print(f"budget notice: cost={cost} budget={msg.get('budgetAmount')} threshold={threshold}")
    if cost < threshold:
        return

    name = f"projects/{project}"
    client = billing_v1.CloudBillingClient()
    if not client.get_project_billing_info(name=name).billing_enabled:
        print(f"{project}: billing already off")
        return
    if os.environ.get("DRY_RUN") == "1":
        print(f"DRY_RUN: would remove billing from {project}")
        return
    client.update_project_billing_info(
        name=name,
        project_billing_info=billing_v1.ProjectBillingInfo(billing_account_name=""))
    print(f"{project}: billing removed at cost {cost}")
