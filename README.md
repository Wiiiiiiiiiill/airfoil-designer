# Airfoil designer, web version

A static copy of the airfoil designer: 900 NACA 4-digit sections scored in advance by the GNN surrogate
at Re 2 million and 6, 8, 10, 12, 14 degrees, with the CFD runs behind the model and the designs checked in CFD.
Nothing runs on a server: the page answers its own requests from the files in data/ (static.js), and
"Run it in your browser" runs the surrogate itself (gnn.js) on a section's mesh, made in advance (graphs/),
with the weights in model/.

Try it locally (a browser will not load the data from file://):

    python3 -m http.server 8000      # in this folder, then open http://localhost:8000

Publish it on GitHub Pages: put this folder's contents in a repository (or its docs/ folder), then
Settings > Pages > Deploy from a branch. Any static host works the same way.
