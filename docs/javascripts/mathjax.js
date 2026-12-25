window.MathJax = {
  tex: {
    tags: "ams",
    processEscapes: true,
    processEnvironments: true
  },
  // Sans figures and letters beside Mulish; a formula wider than its column goes on in the next line.
  output: {
    font: "mathjax-fira",
    mtextInheritFont: true,
    displayAlign: "left",
    displayOverflow: "linebreak",
    linebreaks: { inline: true }
  },
  options: {
    ignoreHtmlClass: "no-mathjax",
    processHtmlClass: "arithmatex"
  }
};
