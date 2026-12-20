# Fill the results block of README.md from results/results.md so no number is retyped.
t = open("README.template.md").read().replace("{{RESULTS}}", open("results/results.md").read())
open("README.md", "w").write(t)
