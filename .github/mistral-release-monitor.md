# Mistral release review

The nightly workflow checks the [Mistral release notes](https://docs.mistral.ai/resources/release-notes)
for new entries. It sends their contents to Codex, tests any proposed client
changes, and opens a draft PR containing the assessment and links, even if no
code change is needed. Test failures are reported in the PR. New releases wait
until the previous review PR is closed; the baseline advances only when the PR
is merged, so closing without merging causes the entries to be reviewed again.

Configure the `OPENAI_API_KEY` Actions secret and allow GitHub Actions to create
pull requests in repository settings. Codex API usage is billable. The workflow
also supports manual runs. Its initial baseline records entries present when the
workflow was added; it does not review older entries retroactively. Changes to
existing release-note pages, API changes without a release note, and models
not announced there are not detected. Check the Actions run for fetch or agent
failures. The release index's HTML structure may change and break detection.

The review job has read-only repository permissions and no persisted Git
credentials. The separate publishing job applies its proposed patch and opens
the PR; changes to `.github` from the agent are rejected. Review the resulting
diff and assessment before merging.
