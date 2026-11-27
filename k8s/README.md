# Part 3: Kubernetes

A cluster with three nodes (one control plane, two workers) running an application in two parts
that talk to each other:

```
                 you: http://localhost:8080
                          |
                   Service "web" (NodePort 30080)
                 /                              \
   worker node 1                                  worker node 2
   +------------------+                           +------------------+
   | pod web-...      |                           | pod web-...      |
   | pod model-...    |                           | pod model-...    |
   +------------------+                           +------------------+
                 \                              /
                   Service "model" (ClusterIP, DNS name "model")
```

- **web** shows a page where you type a review. It has no model. It calls `http://model:8000`.
- **model** serves the sentiment model trained in Part 1.
- Each part runs as two pods, and a spread rule puts one on each worker node. A request to web on
  node 1 is often answered by model on node 2; the page prints which pod and node answered.

## Files

| File | What it defines |
|---|---|
| `kind-cluster.yaml` | The cluster: 1 control-plane node, 2 worker nodes |
| `model.yaml` | Deployment (2 pods, spread, probes, rolling update rule) + internal Service |
| `web.yaml` | Deployment (2 pods, spread, probes) + NodePort Service |
| `rollout-demo.sh` | Rolling update to v2 under load, then rollback |
| `../apps/model`, `../apps/web` | The two small FastAPI services and their Dockerfiles |

## Run it

```bash
make train          # the model image needs models/sentiment.joblib
make cluster        # kind create cluster --config k8s/kind-cluster.yaml
make deploy         # build images, load into the cluster, kubectl apply
kubectl get pods -o wide                 # NODE column: pods sit on both workers
curl "http://localhost:8080/api/predict?text=great%20food"   # shows web node and model node
make rollout-demo   # update model to v2 with zero failed requests, then undo
make cluster-down
```

The cluster runs locally with [kind](https://kind.sigs.k8s.io/) ("Kubernetes in Docker"): each
node is a container that runs a real kubelet. The manifests are plain Kubernetes and would apply
unchanged to AKS; only the image names would point to a registry.

## 1. What are the basic parts of a Kubernetes cluster?

Two kinds of machines.

**Control plane** (the brain; decides, does not run your app):

- **API server**: the only door. `kubectl`, the nodes and all other components talk to it.
- **etcd**: the database holding the desired and current state of everything.
- **Scheduler**: picks a node for every new pod (enough CPU and memory, spread rules).
- **Controller manager**: loops that compare "what should be" with "what is" and fix the
  difference, for example "the Deployment wants 2 pods, there is 1, create one".

**Worker nodes** (the muscles; run your containers):

- **kubelet**: the agent on each node. Gets pod definitions from the API server, starts the
  containers, runs the probes, reports status.
- **Container runtime** (containerd): pulls images and runs containers.
- **kube-proxy**: programs the network rules so a Service address reaches one of its pods.

**The objects you write** (used here):

- **Pod**: one or more containers that live and die together; the smallest unit.
- **Deployment**: "keep N copies of this pod running, and replace them like this on update".
  It manages ReplicaSets, one per version.
- **Service**: a stable name and address in front of changing pods, with load balancing.
  `ClusterIP` is internal, `NodePort` opens a port on every node, `LoadBalancer` asks the cloud
  for a public one.
- Also common: ConfigMap and Secret (configuration), Ingress (HTTP routing from outside),
  Namespace (a folder for objects), PersistentVolume (storage).

The key idea is **declarative**: you describe the state you want in YAML, and the controllers work
continuously to make reality match it.

## 2. How does Kubernetes differ from Red Hat OpenShift?

OpenShift **is** Kubernetes, packaged by Red Hat as a complete product with opinions and support.
Kubernetes is the engine; OpenShift is the whole car.

| | Kubernetes | OpenShift |
|---|---|---|
| What it is | Open-source project; you assemble the rest | Commercial platform built on Kubernetes |
| Install and upgrades | Many ways (kubeadm, AKS, EKS, GKE) | One supported way, operator-driven upgrades |
| Security defaults | Permissive; containers may run as root | Strict: random non-root user, Security Context Constraints |
| Traffic from outside | Ingress + a controller you choose | Routes with a built-in router (Ingress also works) |
| Building images | Not included; use your CI | Built in: BuildConfig, Source-to-Image, ImageStreams |
| Registry, monitoring, logging | Add yourself | Included |
| Web console | Basic dashboard, optional | Full developer and admin console |
| CLI | `kubectl` | `oc` (a superset of `kubectl`) |
| Grouping | Namespace | Project (a namespace with extra access rules) |
| Cost and support | Free; support from your cloud | Subscription; Red Hat support |

Practical consequence: an image that runs as root works on plain Kubernetes and is refused by
OpenShift. The Dockerfiles here switch to a non-root user for that reason. (On OpenShift the image
should also not depend on a fixed user id.)

## 3. How does the application get from the repository to the cluster?

```
git push -> pull request -> CI: lint + tests
merge to main -> build image -> tag with the commit hash -> push to registry (ACR)
              -> deploy to test cluster -> smoke test
              -> approval -> deploy the SAME image to production
```

1. **Build once.** The pipeline (Azure Pipelines) builds one image per commit and tags it with the
   commit hash, never `latest`. The tested image is the one that reaches production.
2. **Store.** The image is pushed to a container registry (Azure Container Registry).
3. **Deploy.** Two common ways:
   - *Push*: the pipeline runs `kubectl apply` or `helm upgrade` against the cluster with the new
     image tag.
   - *Pull (GitOps)*: the pipeline only commits the new tag to a config repository; an agent in
     the cluster (Argo CD or Flux) notices and applies it. Git becomes the record of what runs
     where, and the pipeline needs no cluster credentials.
4. **Per environment**, only configuration differs (replicas, URLs, secrets), kept with Kustomize
   overlays or Helm values, never by rebuilding the image.
5. **Verify.** `kubectl rollout status` must succeed, then a smoke test calls the service.

In this repository the local equivalent is `make deploy`: build, `kind load` (instead of pushing
to a registry), `kubectl apply`, `kubectl rollout status`.

## 4. How does a rolling update work?

A rolling update replaces pods a few at a time so the application never stops.

The Deployment for `model` says:

```yaml
strategy:
  type: RollingUpdate
  rollingUpdate:
    maxSurge: 1        # at most 1 pod more than desired during the update
    maxUnavailable: 0  # never fewer than 2 ready pods
```

When the image changes from `v1` to `v2`:

1. The Deployment creates a new ReplicaSet for v2 and starts **one** v2 pod (surge).
2. The v2 pod must pass its **readiness probe**. Until then the Service sends it no traffic.
3. Once it is ready, one v1 pod is removed from the Service and stopped.
4. Steps 1-3 repeat until all pods are v2. With two pods on two nodes, first one node gets the
   new version, then the other.
5. If the v2 pod never becomes ready, the rollout stops. The v1 pods keep serving; nothing breaks.
6. `kubectl rollout undo deployment/model` scales the old ReplicaSet back up the same way.

`make rollout-demo` shows this: a loop sends five requests per second during the update and the
rollback, and the summary at the end counts answers per version with zero failures.

What makes it safe: readiness probes (without them traffic reaches pods that are still starting),
`maxUnavailable: 0`, more than one replica, and backward-compatible changes (v1 and v2 answer side
by side for a moment, so v2 must not break callers of v1). When that is not enough there are
blue-green (switch all traffic at once) and canary (send 5 % to the new version first) releases.

## What running it on a real cluster showed (2026-11-24)

The manifests were first run on a kind cluster on 2026-11-24. Three things came up:

1. **The rolling update hung.** The extra pod stayed `Pending`: "1 node(s) had untolerated
   taint(s), 2 node(s) didn't match pod topology spread constraints". The spread rule also counted
   the control-plane node, which never runs app pods and so always has 0. Any third pod then looked
   too uneven. Fix: `nodeTaintsPolicy: Honor`, so only nodes the pod may run on are counted.
2. **A few requests failed during every update** (HTTP 500 from web, dropped connections). Kubernetes
   removes a stopping pod from the Service and stops it at the same time, so for a moment traffic
   still reaches a pod that is gone. Fix: a 5-second `preStop` sleep, so the pod keeps serving until
   traffic has moved. After it, the demo ran twice with 0 failed requests out of about 180 each.
3. **Spread is checked only when a pod is placed.** After an update both model pods can end up on
   the same node, because the old pod on the other node still counted at that moment. Kubernetes
   does not move running pods to fix this. Options: accept it for two replicas, run the
   descheduler, or use `maxSurge: 0, maxUnavailable: 1` (replace one pod at a time, briefly one pod
   serving).

The demo script now fails if any request fails, instead of only printing the counts.

### A node dies (tested 2026-11-24)

`docker stop yelp-worker2` for seven minutes, 20 requests at each check:

| Time | What Kubernetes showed | Requests |
|---|---|---|
| 30 s | Node still `Ready`: no heartbeat for less than about 40 s, so nothing changed yet | 2 ok, 18 failed |
| 60 s | Node `NotReady`; its pods leave the Services (kubectl still lists them as Running) | 20 ok |
| 5-7 min | Default 300 s toleration ends; the web pod is recreated on yelp-worker, the old one stays `Terminating` | 20 ok |
| Node back | Node `Ready`; stuck pod cleaned up; all four pods stay on yelp-worker | 20 ok |

Lessons: the first ~40 seconds are the real outage window (client retries in web and more replicas
shorten its effect). Pods do not move back after the node returns. And because both model pods sat
on yelp-worker after earlier updates, losing that node instead would have taken the model down for
about five minutes: finding 3 matters.
