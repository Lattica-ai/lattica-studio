"""Build, deploy, and query an encrypted MNIST model end to end."""

import os
from pathlib import Path

from dotenv import load_dotenv
from lattica_build import build
from lattica_build.examples.advanced import mnist_fc
from lattica_query import OutputConfig, QueryClient, output_context

from lattica_studio import LatticaStudio, InstanceType

MODEL_NAME = "MNIST_FC_WINDOWS_CPP_G4_v2"
ARTIFACT_PATH = "mnist_fc_pipeline.zip"
NUM_QUERIES = 3
MIN_ACCURACY = 0.95
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def main() -> None:
    load_dotenv(ENV_PATH)
    license_key = os.getenv("LATTICA_LICENSE_KEY", "")
    if not license_key:
        raise ValueError("Set LATTICA_LICENSE_KEY to run this example")
    instance_type = InstanceType(os.getenv("LATTICA_INSTANCE_TYPE", InstanceType.G7E_2XLARGE))

    # Build the pipeline locally, then deploy and compile it.
    pipeline_definition = mnist_fc.Pipeline()
    batch_size = pipeline_definition.batch_size
    images, labels = mnist_fc.load_test_set()
    hom_pipeline = pipeline_definition.build_pipeline()
    hom_params = pipeline_definition.build_params()
    artifact = build(
        hom_pipeline,
        hom_params,
        ARTIFACT_PATH,
        display_graph=True,
    )

    # Optional, forward_clear runs the pipeline locally on plaintext tensors for verification.
    # It runs the artifact built above, so it checks exactly what gets deployed.
    clear_result = hom_pipeline.forward_clear(images[:batch_size], artifact=artifact)
    clear_prediction = clear_result.argmax(dim=-1)
    clear_accuracy = (clear_prediction == labels[:batch_size]).sum().item() / batch_size
    print(f"Clear query: accuracy {clear_accuracy * 100:.1f}%")
    if clear_accuracy < MIN_ACCURACY:
        raise RuntimeError(
            f"Clear MNIST accuracy {clear_accuracy:.1%} is below "
            f"the required {MIN_ACCURACY:.1%}"
        )


    with LatticaStudio(license_key) as studio:
        # Optional, display the list of all models in the account.
        # models = studio.models.list()
        # studio.models.display(models)
        # Optional, stop all workers of all models in the account.
        # for model in models:
        #     studio.workers.stop(model.id)
        # Optional, deactivate all models in the account.
        # for model in models:
        #     studio.models.deactivate(model.id)

        model_id = studio.deploy(
            artifact,
            MODEL_NAME,
            instance_type=instance_type,
        )
        # Optional, load existing model by name instead of deploying a new one
        model = studio.models.get_by_name(MODEL_NAME)
        model_id = model.id

        # A worker must be running to serve encrypted queries.
        with studio.workers.running(model_id, stop_on_exit=True):
            token = studio.tokens.create(model_id, name=MODEL_NAME, save=True)

            with QueryClient(token) as client:
                # Generates FHE keys and uploads the evaluation key.
                # The secret key never leaves this machine.
                sk = client.keys.ensure()

                for i in range(NUM_QUERIES):
                    print(f"Running encrypted query {i + 1}...")
                    batch = slice(i * batch_size, (i + 1) * batch_size)
                    print(f"{images[batch].shape=}...")

                    result = client.query.encrypted(images[batch], key=sk)

                    prediction = result.argmax(dim=-1)
                    accuracy = (prediction == labels[batch]).sum().item() / batch_size

                    print(f"Query {i + 1}: accuracy {accuracy * 100:.1f}%")
                    if accuracy < MIN_ACCURACY:
                        raise RuntimeError(
                            f"MNIST query accuracy {accuracy:.1%} is below "
                            f"the required {MIN_ACCURACY:.1%}"
                        )


if __name__ == "__main__":
    with output_context(OutputConfig(color=True)):
        main()
