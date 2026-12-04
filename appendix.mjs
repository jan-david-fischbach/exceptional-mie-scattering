// Appendix handling that keeps the web and LaTeX outputs consistent.
//
// 1. Appendix headings (headings labelled "app-...") are lettered A, B, ... on the web.
//    The LaTeX export numbers them itself after \appendix.
// 2. Cross-references with "%s" in their text, e.g. [Appendix %s](#app-magnetic), keep
//    that text as their template, so the LaTeX export writes Appendix~\ref{app-magnetic}
//    (a hyperlink) instead of the plain text "Appendix C".
const toText = (node) => node.value ?? (node.children ?? []).map(toText).join('');

const plugin = {
  name: 'Appendix numbering',
  transforms: [
    {
      name: 'appendix-enumerators',
      doc: 'Letter the appendix headings and keep "%s" reference templates.',
      stage: 'document',
      plugin: (_, utils) => (tree) => {
        let count = 0;
        utils.selectAll('heading', tree).forEach((node) => {
          if (node.identifier?.startsWith('app-')) {
            node.enumerator = String.fromCharCode('A'.charCodeAt(0) + count++);
          }
        });
        utils.selectAll('crossReference,link', tree).forEach((node) => {
          const text = toText(node);
          if (!node.template && text.includes('%s')) node.template = text;
        });
      },
    },
  ],
};

export default plugin;
