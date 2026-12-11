export default function About() {
  return (
    <div className="stack prose">
      <section className="card">
        <h2>About ROP Vision AI</h2>
        <p>ROP Vision AI is an independent, re-implemented interface and API for the approach described in
          <em> “Explainable Deep Learning Framework for Early Risk Prediction of Retinopathy of Prematurity Using EfficientNet-B3 and Grad-CAM”</em>
          (U. C. Pravallika, L. B. Vignesh, Sinchana Suresh G., N. Nanda Vardhan Reddy; Alliance University, 2026; <a href="https://github.com/BhupalaVignesh/explainable-deep-learning-framework-for-early-risk-prediction-of-retinopathy-of-prematurity-using-ef" target="_blank" rel="noreferrer">original repository</a>).
          The model idea, architecture choice and preprocessing come from that work; this project does not claim a new model.</p>
        <p>The original repository has no open-source licence, so its code is not copied here. This codebase was written from scratch
          to reproduce the documented pipeline, and the differences are listed in <code>docs/CHANGES_FROM_ORIGINAL.md</code>.</p>
      </section>
      <section className="card">
        <h2>What the model does and does not do</h2>
        <ul>
          <li>Binary output only: <b>No ROP</b> vs <b>ROP</b>. It does not grade stage, zone, or plus disease, and it is not a risk score.</li>
          <li>The displayed probability is the sigmoid output for the predicted class, not a calibrated clinical risk.</li>
          <li>No trained weights were published with the original project. Without a checkpoint you train yourself, the app runs in demo mode.</li>
          <li>Grad-CAM shows where the network's evidence came from. It is not a lesion map.</li>
        </ul>
      </section>
      <section className="card">
        <h2>Data</h2>
        <p>A suitable public dataset is Timkovič J. et al., <a href="https://doi.org/10.1038/s41597-024-03409-7" target="_blank" rel="noreferrer">Retinal Image Dataset of Infants and Retinopathy of Prematurity</a>,
          Sci Data 11, 814 (2024): 6,004 images from 188 infants, free for non-commercial use with citation. Splits must be made per patient.</p>
      </section>
      <section className="card disclaimer">
        <h2>Disclaimer</h2>
        <p>Research and education prototype. Not a medical device, not clinically validated, and not for diagnosis or treatment decisions.
          Do not upload identifiable patient information.</p>
      </section>
    </div>
  );
}
