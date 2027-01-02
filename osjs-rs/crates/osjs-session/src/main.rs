fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--demo") {
        if let Err(e) = osjs_session::host_demo() {
            eprintln!("osjs demo failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    println!("osjs-session host stub; use --demo for a MockBackend smoke run");
    println!("On EwokOS, /bin/osjs-session is started by /etc/init0.rd.");
}
