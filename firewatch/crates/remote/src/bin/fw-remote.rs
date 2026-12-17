//! fw-remote <url> <GET|POST> <chemin> [corps.json] : essai du serveur d'inférence (jeton dans FIREWATCH_TOKEN)
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 { eprintln!("usage : fw-remote <url> <GET|POST> <chemin> [corps.json]"); return Ok(()); }
    let body = a.get(4).map(|p| serde_json::from_slice(&std::fs::read(p).unwrap())).transpose()?;
    let tok = std::env::var("FIREWATCH_TOKEN").unwrap_or_default();
    let v = firewatch_remote::call(&a[2], &a[1], &tok, &a[3], body).await?;
    println!("{}", serde_json::to_string_pretty(&v)?);
    Ok(())
}
