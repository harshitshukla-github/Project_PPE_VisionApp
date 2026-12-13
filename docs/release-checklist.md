# PPB Check — release checklist

The three completion gates from the [roadmap](../agents.md#14-phased-roadmap):
P5 is done; the privacy review and the P7 cutover are open. Record the
decision or verification evidence before checking an item off.

| Gate | Current status | Completion condition |
|---|---|---|
| Privacy review and app release (P3/P6) | Blocked on notice wording approval | The company privacy reviewer approves the wording, then Priyanka prepares the release build |
| Dashboard completion (P5) | Done (#53, #55) | Confirmations and editing your own name are built in the dashboard, the mock backend sorts like the server, and all are verified |
| Required worker login (P7) | Built; cutover pending | The release build is on every phone in use, each site confirms it, and there are no unsigned checks for three working days in a row |

The release sequence is: privacy approval, Priyanka's release build, rollout
to every phone, then the P7 cutover once its observation condition is met.
The P5 dashboard work is done (#55), so the dashboard phase is finished.

## 1. Privacy review and app release

**No app release until the notice wording passes the company's privacy
check.** The notice and its review requirement are in
[checks-api.md §5](checks-api.md#5-consent-mobile-app) and
[§10, point 1](checks-api.md#10-decisions-on-the-review-questions).

- [x] **The app keeps no copy of a photo** (Priyanka, one mobile PR with the
  next item). The app deletes its own copy once the check is over: when the
  worker leaves the Result screen, or straight away if the check failed; a
  sweep at start-up removes any left behind. Only its own cache, never a
  gallery original. History keeps the results without their photos.
  Done in #57; on phones in Expo Go (SDK 58), an iPhone and Harshit's
  Android phone logged each copy going (leaving Result, a failed check,
  and the start-up sweep), and nothing outside the app's cache was touched.
- [x] **Picking a photo from the gallery is development-only** (the same
  PR). The Capture screen shows it only when `__DEV__` is true, so a release
  build takes photos with the camera only: a worker can't submit an old
  photo, or someone else's, and the app never asks for gallery access.
  Done in #57, with tests that hide both entry points when `__DEV__` is
  false. `photosPermission` stays in `mobile/app.json` until the EAS build
  profiles exist (#57).
- [ ] The brief ([privacy-check-brief.md](privacy-check-brief.md)) is sent to
  the company privacy reviewer. Send it once the two items above are merged,
  so the brief describes the app the reviewer is approving (the notice
  already names admins, #54). Record who and when below.
- [ ] Any requested wording changes are applied to the contract and the
  server notice, with a new notice version as required by §5; record the
  approved version. Wording-only changes are server changes and need no
  app update: the app displays the server's `text` and `training_question`.
  If no wording change is needed, record that.
- [ ] The company privacy reviewer approves the exact notice wording.
  Record the reviewer, date and approval reference below.
- [ ] Before the release build, record what it needs (Harshit, with
  Priyanka): who owns the Expo (EAS) project; the iOS bundle identifier and
  Android package name (`mobile/app.json` has neither yet, and they are hard
  to change once the app is out); how the build reaches phones (iPhones need
  an Apple Developer account, then TestFlight or ad hoc; Android, an APK or
  Play's internal testing); and the server address it uses. A release build
  may refuse the plain `http://` that Expo Go allows, so the server likely
  needs HTTPS before the rollout. The setup for that is ready
  ([deployment.md](deployment.md)); it needs a machine and a domain name.
- [x] **A check's upload works without `mobile/.env`** (Priyanka, before the
  release build). In SDK 58, Expo replaces the app's `fetch` with its own
  (`expo/fetch`), which can't send the photo as React Native's
  `{ uri, name, type }`, so the check fails with "Can't reach server"
  (`Unsupported FormDataPart implementation`). Today only the untracked
  `mobile/.env` (`EXPO_PUBLIC_USE_RN_FETCH=1`) avoids it, and a release build
  made from git won't have that file. Preferred fix: send the photo as
  `expo-file-system`'s `File`, which Expo's `fetch` accepts, with a test that
  the request carries the photo. Otherwise put the setting in the committed
  build configuration (for example `eas.json`'s `env`). Found in the Android
  test of #57.
  Done in #60: the photo goes as a part that both `fetch`es can send (React
  Native's `uri`, `name` and `type`, plus a `bytes()` reader for Expo's), with
  tests that run Expo's own encoder. On phones in Expo Go (SDK 58), with
  Expo's `fetch`: on an iPhone, three camera checks got a verdict and each
  copy went on leaving Result; on Harshit's Android phone, with no
  `mobile/.env` at all, a camera check stored the whole JPEG and a failed
  check deleted its copy. React Native's `fetch` (the old flag) still uploads.
- [ ] After approval, **Priyanka prepares the release build** with login,
  the photo notice, the name **PPB Check** and the new icon.
- [ ] Verify the installed release build: the name and icon, sign-in,
  first-login PIN change, photo notice, a check (it reaches the server, so
  the upload item above is confirmed), and the training choice in Settings.
  Record the build identifier and verification result.

The release build is the first place the new name and icon appear on the
phone. Expo Go shows its own branding; the existing Expo Go phone tests do
not complete this release-build verification.

| Evidence | Record |
|---|---|
| Brief sent to the reviewer (who, date) | Pending |
| Privacy reviewer, approval date and reference | Pending |
| Approved notice version / wording change reference | Pending |
| Release build needs (EAS owner, app identifiers, distribution, server address) | Pending |
| Release build identifier and verification result | Pending |

## 2. Dashboard decisions — P5

The last three P5 decisions, made by Harshit and recorded in
[admin-api.md §12](admin-api.md#12-decisions-on-the-review-questions), points
7–9 (#53).

| Decision | Answer / reference |
|---|---|
| Should Reset password, Reset PIN and Deactivate ask for confirmation first? | **Yes,** all three, for users and workers. Reactivate and Edit don't (§12, 7) |
| Can a dashboard user edit their own name? | **Yes.** Their role, site and active flag stay locked (§12, 8) |
| What order should the job matrix save and display the requirements in? | **Head to toe,** kept by the server (§12, 9) |

- [x] All three answers are recorded.
- [x] The contract changes are merged in [admin-api.md](admin-api.md) (#53).
- [x] Requirement order is built in the server, with migration `0006` (#53).
- [x] The confirmations and editing your own name are built in the dashboard,
  and the mock backend sorts requirements like the server; verify them (#55).
  Verified in a browser against the real server: each dialog's wording,
  Cancel sending nothing, Reactivate not asking, Edit on your own row
  offering only the name and updating the header, a matrix item switched on
  saving in its place, and the dialogs drawing above dimmed rows.
- [x] Mark P5 finished in the roadmap only after that work is complete.

## 3. Required worker login — P7

Keep `PPB_WORKER_AUTH=optional` until **all** readiness checks below pass.
This gate depends on the privacy approval and release build in item 1.
The cutover procedure remains [auth-api.md §5](auth-api.md#5-changes-to-existing-endpoints).

- [ ] Every phone in use has the release build from item 1. Each site's
  supervisor confirms this for their site; record the site confirmations
  and build identifier.
- [ ] No check without a login has reached the server for **three working
  days in a row**. Record the observation dates and evidence from the
  dashboard's unsigned-check count or server logs. A zero count alone does
  not replace the site confirmations.
- [ ] **Harshit (admin)** switches worker login to `required`, either in
  the dashboard's `worker_auth` setting or with
  `PPB_WORKER_AUTH=required` in `.env` and a server restart.
  Check the effective setting: a saved dashboard override wins over `.env`
  until cleared. The dashboard change is recorded in the audit log.
- [ ] Verify a signed-in check still works and a request without a token
  gets `401 not_authenticated`. Record the cutover date and evidence here
  and in auth-api.md §5.

**Rollback:** set the effective worker login setting back to `optional`,
using the dashboard if it holds an override. Login-capable phones continue
to work. Record any rollback and its reason before retrying the cutover.

| Evidence | Record |
|---|---|
| Release build and confirmation from each site | Pending |
| Three working days observed and unsigned-check evidence | Pending |
| Cutover date, effective setting and verification result | Pending |
| Rollback, if needed | None recorded |
