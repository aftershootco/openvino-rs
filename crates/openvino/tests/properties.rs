use openvino::{CompiledModel, Core, DeviceType, ElementType, RwPropertyKey, Shape, Tensor};

// Self-contained identity network: no downloads, external weights or cache files.
const IDENTITY: &[u8] = br#"<net name="identity" version="11">
<layers>
  <layer id="0" name="x" type="Parameter" version="opset1">
    <data shape="2" element_type="f32"/>
    <output><port id="0" precision="FP32"><dim>2</dim></port></output>
  </layer>
  <layer id="1" name="y" type="Result" version="opset1">
    <input><port id="0" precision="FP32"><dim>2</dim></port></input>
  </layer>
</layers>
<edges><edge from-layer="0" from-port="0" to-layer="1" to-port="0"/></edges>
</net>"#;

fn assert_prediction(model: &mut CompiledModel) -> anyhow::Result<()> {
    let mut input = Tensor::new(ElementType::F32, &Shape::new(&[2])?)?;
    input.get_data_mut::<f32>()?.copy_from_slice(&[-5.0, 7.0]);
    let mut request = model.create_infer_request()?;
    request.set_input_tensor(&input)?;
    request.infer()?;
    let output = request.get_output_tensor()?;
    assert_eq!(output.get_data::<f32>()?, &[-5.0, 7.0]);
    Ok(())
}

#[test]
fn core_properties_round_trip_and_apply_to_compilation() -> anyhow::Result<()> {
    let mut core = Core::new()?;
    core.set_property(&DeviceType::CPU, &RwPropertyKey::InferenceNumThreads, "1")?;
    assert_eq!(
        core.get_property(&DeviceType::CPU, &RwPropertyKey::InferenceNumThreads.into())?,
        "1"
    );
    core.set_properties(
        &DeviceType::CPU,
        [
            (RwPropertyKey::InferenceNumThreads, "2"),
            (RwPropertyKey::NumStreams, "1"),
        ],
    )?;
    assert_eq!(
        core.get_property(&DeviceType::CPU, &RwPropertyKey::InferenceNumThreads.into())?,
        "2"
    );
    assert_eq!(
        core.get_property(&DeviceType::CPU, &RwPropertyKey::NumStreams.into())?,
        "1"
    );
    let model = core.read_model_from_buffer(IDENTITY, None)?;
    let mut compiled = core.compile_model(&model, DeviceType::CPU)?;
    assert_eq!(compiled.get_property(&RwPropertyKey::NumStreams.into())?, "1");
    assert_prediction(&mut compiled)
}

#[test]
fn invalid_properties_return_errors_without_breaking_inference() -> anyhow::Result<()> {
    let mut core = Core::new()?;
    // Core can defer device-property validation until plugin initialization.
    let invalid = core.set_property(
        &DeviceType::CPU,
        &RwPropertyKey::HintPerformanceMode,
        "INVALID_MODE",
    );
    let model = core.read_model_from_buffer(IDENTITY, None)?;
    assert!(invalid.is_err() || core.compile_model(&model, DeviceType::CPU).is_err());
    core.set_property(
        &DeviceType::CPU,
        &RwPropertyKey::HintPerformanceMode,
        "LATENCY",
    )?;
    assert_eq!(
        core.get_property(&DeviceType::CPU, &RwPropertyKey::HintPerformanceMode.into())?,
        "LATENCY"
    );
    let mut compiled = core.compile_model(&model, DeviceType::CPU)?;
    assert!(compiled
        .set_property(
            &RwPropertyKey::Other("INVALID_TEST_PROPERTY".into()),
            "INVALID_VALUE",
        )
        .is_err());
    assert_prediction(&mut compiled)
}
