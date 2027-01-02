use serde_json::json;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};
use tauri::{AppHandle, Emitter};
use tokio::{
    fs,
    io::{AsyncReadExt, AsyncWriteExt},
};
const BASE: &str = "https://tablebase.lichess.ovh/tables/standard/";
async fn valid(p: &Path, hash: &str) -> bool {
    let Ok(mut f) = fs::File::open(p).await else {
        return false;
    };
    let mut c = md5::Context::new();
    let mut buf = vec![0; 65536];
    loop {
        match f.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => c.consume(&buf[..n]),
            Err(_) => return false,
        }
    }
    format!("{:x}", c.finalize()) == hash
}
pub async fn download(
    app: AppHandle,
    dir: PathBuf,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    fs::create_dir_all(&dir).await?;
    let client = reqwest::Client::builder()
        .read_timeout(std::time::Duration::from_secs(60))
        .build()?;
    let md = client
        .get(format!("{BASE}md5"))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let hashes: HashMap<_, _> = md
        .lines()
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            let h = w.next()?;
            Some((w.next()?, h))
        })
        .collect();
    let re = regex::Regex::new(r#"href="([KQRBNPv]+\.rtb[wz])""#)?;
    let mut files = vec![];
    for sub in ["3-4-5-wdl", "3-4-5-dtz"] {
        let index = client
            .get(format!("{BASE}{sub}/"))
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        let before = files.len();
        for cap in re.captures_iter(&index) {
            files.push((sub, cap[1].to_string()))
        }
        if files.len() == before {
            return Err("Empty index".into());
        }
    }
    for (i, (sub, name)) in files.iter().enumerate() {
        let h = hashes.get(name.as_str()).ok_or("Missing MD5")?;
        let dst = dir.join(name);
        if valid(&dst, h).await {
            continue;
        }
        let tmp = dir.join(format!("{name}.part"));
        let mut n = fs::metadata(&tmp).await.map_or(0, |m| m.len());
        if n > 0 && valid(&tmp, h).await {
            fs::rename(tmp, dst).await?;
            continue;
        }
        let url = format!("{BASE}{sub}/{name}");
        let mut r = client
            .get(&url)
            .header("Range", format!("bytes={n}-"))
            .send()
            .await?;
        if r.status() == 416 {
            r = client.get(url).send().await?;
        }
        let mut r = r.error_for_status()?;
        if r.status() != 206 {
            n = 0
        }
        let mut f = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(n > 0)
            .truncate(n == 0)
            .open(&tmp)
            .await?;
        let mut last = 0;
        while let Some(bytes) = r.chunk().await? {
            f.write_all(&bytes).await?;
            n += bytes.len() as u64;
            if n - last > 262144 || last == 0 {
                app.emit(
                    "tables",
                    json!({"name":name,"index":i+1,"total":files.len(),"bytes":n}),
                )?;
                last = n;
            }
        }
        f.flush().await?;
        drop(f);
        if !valid(&tmp, h).await {
            fs::remove_file(tmp).await?;
            return Err(format!("MD5 mismatch: {name}").into());
        }
        fs::rename(tmp, dst).await?;
    }
    Ok(())
}
