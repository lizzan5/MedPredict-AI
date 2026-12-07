
import { ShieldAlert } from "lucide-react";

export default function MedicalDisclaimer() {
  return (
    <div className="v2-medical-disclaimer">
      <ShieldAlert size={22} />

      <div>
        <strong>
          Educational research prototype
        </strong>

        <p>
          MedPredict AI is trained on simulated
          patient records. Its outputs are not
          medical diagnoses and must not replace
          professional medical advice.
          Experimental benchmark accuracy does
          not establish clinical reliability.
        </p>
      </div>
    </div>
  );
}
