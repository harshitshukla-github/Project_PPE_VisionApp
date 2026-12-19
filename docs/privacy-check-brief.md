# Privacy check: the photo notice in the PPB Check app

For: whoever handles privacy for the company
From: Harshit (PPB project owner)
Status: waiting for the privacy check. Nothing goes out in an app release
until it passes (`docs/checks-api.md` §10, point 1).

## What we're asking

Please check that the notice below tells workers truthfully and clearly what
happens to their photos, and say either:

- **it passes as it is,** or
- **what to change.** The text comes from our server, so a change of wording
  doesn't need a new version of the app.

The questions at the end are the points we're least sure about.

## Where it's used

- The app is for a client's work sites in **Texas, United States**. The
  people photographed are workers there.
- The server, with its database and photos, will run on a rented machine in
  the United States. Which hosting company, and whether the account is the
  client's or ours, isn't decided yet.
- The notice says "the company's server". A worker will probably take that to
  mean their employer (question 2).

## The notice, as a worker sees it

The app shows it after a worker signs in and sets their own PIN, before the
main screens. It is shown again whenever its wording changes, including when
a retention period changes.

> Photos from your PPE checks are kept on the company's server for up to
> 90 days, so your site's supervisors and the system's administrators can
> review checks. When the app can't tell from the photo alone, it is also
> sent to Google's Gemini service to check it. Ask your supervisor if you
> want your photos deleted.
>
> Can we also keep your photos for up to 730 days to improve the PPE
> detector? You can change this in Settings at any time.
>
> [ No / Yes switch, set to **No** ] **Continue**

The two periods are filled in from the server's settings (90 and 730 days
today).

## What the system actually does

**Taking and keeping photos**
- The worker is photographed to check their safety equipment (hard hat, vest,
  gloves and so on) for the job they're doing.
- The detector looks for equipment and for people in the photo. It doesn't
  recognise faces, measure a face or hand, or work out who someone is: that
  comes from the worker's sign-in, or from the worker ID sent with a check
  made without signing in. Faces and hands can be seen in the stored photos.
- The server keeps a photo only once the worker has answered the notice.
  A check made before that, or without signing in, is recorded without its
  photo. If the app can't fetch the notice, checks still work and no photo is
  kept for a worker who has never answered.
- Once a worker has answered **any** version, photos keep being saved while a
  newer version is waiting for their answer.
- Location (GPS) data is removed from a photo before it is stored. Other
  camera details in the file are left as they are.
- **On the worker's phone,** the app takes photos with the camera only; it
  doesn't let a worker pick an existing photo from the phone's gallery. The
  app deletes its own copy of the photo once the check is over: when the
  worker leaves the result, or straight away if the check couldn't be sent.
  A copy left behind (say, if the app was closed mid-check) is deleted the
  next time the app starts. The app's History keeps the last 100 results
  (the verdict, what was found or missing, the job and the time), without
  their photos.

**Who sees them**
- Dashboard **admins (every site)** and the **supervisors of the worker's
  site**. Workers can't see anyone else's checks. Opening a photo isn't
  logged; restricting who can open it is the control.
- Whoever has access to the server itself could read the stored files.

**Google Gemini**
- When the detector isn't sure, a copy of the photo is sent to Google's API
  for a second opinion. This is switched on by default, and an admin can
  switch it off.
- The copy sent is re-saved (and shrunk if large), without location or other
  camera details. It still shows the person.
- Gemini is asked only whether the missing equipment is worn, never who the
  person is.
- We haven't set or checked which country Google processes the photo in.
- Explanations of a failed check send Gemini text only, never the photo.

**How long**
- 90 days after the check, or 730 days with the worker's "Yes". The server
  deletes expired photos once a day.
- The periods **in force today** apply to every stored photo. If an admin
  changes a period, it also applies to photos taken under the earlier notice,
  including before the worker has seen the new one.
- Withdrawing a "Yes" (in Settings) puts the worker's earlier photos back
  under the 90-day rule, and none of them is exported for training again.

**Training**
- Photos with a "Yes" can be exported, by a command on the server, into a
  training folder. Each one comes with the safety findings (including any
  supervisor's decision), the job, the time and the check's number, but no
  worker ID or name. The photo itself shows the person, and the check's
  number can be matched back in the database.

**Deletion and records**
- The worker asks their supervisor, and an admin deletes all of that worker's
  photos from the dashboard. The check records (the verdicts) stay.
- Each answer to the notice is recorded with the version the worker saw.
  Answers, reviews, deletions and exports are written to an audit log.
- A developer setting that saves every upload exactly as received is off by
  default, and must stay off in real use.

## Texas law: what we found

We aren't lawyers. These are the Texas laws that looked closest, read on the
state's own site in December 2026, so you can confirm or correct them. It isn't a
full list: we haven't looked at federal law or employment law.

| Law (Texas Business & Commerce Code) | What it says | Why it may or may not apply |
|---|---|---|
| [§ 503.001](https://statutes.capitol.texas.gov/Docs/BC/htm/BC.503.htm), biometric identifiers | Tell people and get their consent before capturing a retina or iris scan, fingerprint, voiceprint, or record of hand or face geometry for a commercial purpose. Sharing one is restricted, it must be destroyed within a year of no longer being needed, and the penalty is up to $25,000 per violation | We store ordinary photos and make no face or hand measurements. Is a photo alone a "record of hand or face geometry"? |
| [§ 503.001(e)(2) and (f)](https://statutes.capitol.texas.gov/Docs/BC/htm/BC.503.htm), training AI models (in force since 1 January 2026) | The rules in the row above don't apply to training, processing or storing biometric identifiers to develop or train AI models, unless the system is used to identify a specific person. Under (f), one captured for training and then used for another commercial purpose falls back under the row above's rules on keeping and destroying it, and its penalties | Our system doesn't identify anyone. The exemption probably doesn't cover the 90-day copies kept for supervisors to review. Photos kept for training (up to 730 days, after a "Yes") stay open to supervisors in the dashboard too: does that count as another purpose under (f)? Copies exported for training are used for nothing else. Does the exemption apply, and to which photos? |
| [Chapter 541](https://statutes.capitol.texas.gov/Docs/BC/htm/BC.541.htm), Texas Data Privacy and Security Act | Gives people rights over their personal data | It leaves out people acting in an employment context (§ 541.001) and data used within a person's work role (§ 541.003(15)). Does using photos to train the detector stay within that role? |
| [§ 521.053](https://statutes.capitol.texas.gov/Docs/BC/htm/BC.521.htm), data breaches | Tell the people affected within 60 days if sensitive personal information is taken | We store names, worker IDs, photos and check results, and no ID, bank or health records. Does any of it count as "sensitive personal information" (§ 521.002)? |
| [§ 521.053(i)](https://statutes.capitol.texas.gov/Docs/BC/htm/BC.521.htm), breaches affecting 250 or more Texans | Also tell the Texas attorney general within 30 days, using the form on the attorney general's website | It depends on the same question as the row above |

## Questions for you

1. **Copies already used for training.** After a worker withdraws, a copy
   already exported for training (and anything a model learned from it)
   isn't removed. Does the notice need to say so?
2. **Whose server, and where.** If the client doesn't run the server itself,
   is "the company's server" still accurate, or should the notice name who
   runs it? Training may run on a rented cloud computer, so exported photos
   may leave that server. Does the notice need to say where photos are
   stored and processed, or that someone outside the United States could see
   them, if that's the case?
3. **Changed periods.** Is it acceptable that a longer period applies to
   photos already stored, before the worker has answered the new notice? If
   not, we can change how the system applies it.
4. **Google.** Should the notice say more about Google's handling of the
   photo (for example, whether Google uses it to train its own models, under
   the terms we have with Google)?
5. **The law that applies in Texas.** Is our reading of the laws above
   right, and does any other law apply? Does any of them require something
   the notice doesn't cover? For example, a named contact for privacy
   questions, or a way to complain.
6. **Reading level and language.** Site workers may not read English well,
   and some may read Spanish better. The app and the notice are in English
   only. Is that enough, or is a Spanish version needed?

Please send your answer, or the changes you want, to Harshit. Wording changes
go into the server (`src/checks/consent.py`), and the app shows the new
version to each worker.
