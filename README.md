# Airfoil designer, read-only version

A static copy of the airfoil designer: 180 NACA 4-digit sections scored in advance by the GNN surrogate
at Re 2 million and 8 degrees, with the CFD runs behind the model and the designs checked in CFD.
Nothing runs on a server: the page answers its own requests from the files in data/ (static.js).

Try it locally (a browser will not load the data from file://):

    python3 -m http.server 8000      # in this folder, then open http://localhost:8000

Publish it on GitHub Pages: put this folder's contents in a repository (or its docs/ folder), then
Settings > Pages > Deploy from a branch. Any static host works the same way.
